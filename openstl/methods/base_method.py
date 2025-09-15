from typing import Dict, List, Union
import numpy as np

import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from contextlib import suppress
from timm.utils import NativeScaler
from timm.utils.agc import adaptive_clip_grad

from openstl.core import metric
from openstl.core.optim_scheduler import get_optim_scheduler
from openstl.utils import gather_tensors_batch, get_dist_info, ProgressBar
from openstl.utils.main_utils import mis_loss_func, eval_quantiles
from openstl.core.metrics import MAE, MSE

has_native_amp = False
import pdb
try:

    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_native_amp = True
except AttributeError:
    pass

from torch.autograd import grad
class Base_method(object):
    """Base Method.

    This class defines the basic functions of a video prediction (VP)
    method training and testing. Any VP method that inherits this class
    should at least define its own `train_one_epoch`, `vali_one_epoch`,
    and `test_one_epoch` function.

    """

    def __init__(self, args, device, steps_per_epoch):
        super(Base_method, self).__init__()
        self.args = args
        self.dist = args.dist
        self.device = device
        self.config = args.__dict__
        self.criterion = None
        self.model_optim = None
        self.scheduler = None
        if self.dist:
            self.rank, self.world_size = get_dist_info()
            assert self.rank == int(device.split(':')[-1])
        else:
            self.rank, self.world_size = 0, 1
        self.clip_value = self.args.clip_grad
        self.clip_mode = self.args.clip_mode if self.clip_value is not None else None
        # setup automatic mixed-precision (AMP) loss scaling and op casting
        self.amp_autocast = suppress  # do nothing
        self.loss_scaler = None
        # setup metrics
        if 'weather' in self.args.dataname:
            self.metric_list, self.spatial_norm = ['mse', 'rmse', 'mae'], True
        else:
            self.metric_list, self.spatial_norm = ['mse', 'mae'], False

    def _build_model(self, **kwargs):
        raise NotImplementedError

    def _init_optimizer(self, steps_per_epoch):
        return get_optim_scheduler(
            self.args, self.args.epoch, self.model, steps_per_epoch)

    def _init_distributed(self):
        """Initialize DDP training"""
        if self.args.fp16 and has_native_amp:
            self.amp_autocast = torch.cuda.amp.autocast
            self.loss_scaler = NativeScaler()
            if self.rank == 0:
               print('Using native PyTorch AMP. Training in mixed precision (fp16).')
        else:
            print('AMP not enabled. Training in float32.')
        self.model = NativeDDP(self.model, device_ids=[self.rank],
                               broadcast_buffers=self.args.broadcast_buffers,
                               find_unused_parameters=self.args.find_unused_parameters)

    def train_one_epoch(self, runner, train_loader, **kwargs): 
        """Train the model with train_loader.

        Args:
            runner: the trainer of methods.
            train_loader: dataloader of train.
        """
        raise NotImplementedError

    def _predict(self, batch_x, batch_y, **kwargs):
        """Forward the model.

        Args:
            batch_x, batch_y: testing samples and groung truth.
        """
        raise NotImplementedError

    def _dist_forward_collect(self, data_loader, length=None, gather_data=False):
        """Forward and collect predictios in a distributed manner.

        Args:
            data_loader: dataloader of evaluation.
            length (int): Expected length of output arrays.
            gather_data (bool): Whether to gather raw predictions and inputs.

        Returns:
            results_all (dict(np.ndarray)): The concatenated outputs.
        """
        # preparation
        results = []
        length = len(data_loader.dataset) if length is None else length
        if self.rank == 0:
            prog_bar = ProgressBar(len(data_loader))

        # loop
        for idx, (batch_x, batch_y) in enumerate(data_loader):
            if idx == 0:
                part_size = batch_x.shape[0]
            with torch.no_grad():
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                pred_y,_ = self._predict(batch_x, batch_y)

            if gather_data:  # return raw datas
                results.append(dict(zip(['inputs', 'preds', 'trues'],
                                        [batch_x.cpu().numpy(), pred_y.cpu().numpy(), batch_y.cpu().numpy()])))
            else:  # return metrics
                eval_res, _ = metric(pred_y.cpu().numpy(), batch_y.cpu().numpy(),
                                     data_loader.dataset.mean, data_loader.dataset.std,
                                     metrics=self.metric_list, spatial_norm=self.spatial_norm, return_log=False)
                eval_res['loss'] = self.criterion(pred_y, batch_y).cpu().numpy()
                for k in eval_res.keys():
                    eval_res[k] = eval_res[k].reshape(1)
                results.append(eval_res)

            if self.args.empty_cache:
                torch.cuda.empty_cache()
            if self.rank == 0:
                prog_bar.update()

        # post gather tensors
        results_all = {}
        for k in results[0].keys():
            results_cat = np.concatenate([batch[k] for batch in results], axis=0)
            # gether tensors by GPU (it's no need to empty cache)
            results_gathered = gather_tensors_batch(results_cat, part_size=min(part_size*8, 16))
            results_strip = np.concatenate(results_gathered, axis=0)[:length]
            results_all[k] = results_strip
        return results_all

    def _nondist_forward_collect(self, data_loader, length=None, gather_data=False):
        """Forward and collect predictions with batch-wise metric calculation.

        Args:
            data_loader: dataloader of evaluation.
            length (int): Expected length of output arrays.
            gather_data (bool): Whether to gather raw predictions and inputs.

        Returns:
            results_all (dict): The concatenated outputs with metrics.
        """
        results = []
        prog_bar = ProgressBar(len(data_loader))
        length = len(data_loader.dataset) if length is None else length

        # Initialize lists to store batch results
        all_preds = []
        all_trues = []
        all_masks = []
        all_inputs = []
        all_pinball_losses = []
        all_mis_losses = []
        all_coverages = []
        all_mils = []
        all_maes = []
        all_mses = []
        all_mse_tvs = []
        single_pinball_loss = []
        single_mis_loss = []
        all_empirical_coverages = []
        for i, (batch_x, batch_y, batch_masks, batch_quantiles) in enumerate(data_loader):
            # if i == 50:
            #     break
            pred_y = torch.empty((batch_y.shape[0], len(data_loader.dataset.quantiles), batch_y.shape[1], batch_y.shape[2], batch_y.shape[3], batch_y.shape[4]))
            num_quantiles = len(data_loader.dataset.quantiles)
            with torch.no_grad():
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                batch_quantiles = batch_quantiles.to(self.device)

                # Calculate intervals and assign predictions
                num_intervals = num_quantiles // 2  # Assuming symmetric intervals

                for j in range(num_intervals):
                    # Calculate interval from outer to inner quantiles
                    lower_idx = j
                    upper_idx = num_quantiles - 1 - j  # Convert to positive indexing
                    interval = (batch_quantiles[:, upper_idx:upper_idx+1] -
                            batch_quantiles[:, lower_idx:lower_idx+1])
                    # Get predictions for this interval
                    interval_pred, _ = self._predict([batch_x, interval], batch_y)

                    # Assign predictions directly
                    pred_y[:, j:j+1, ...] = interval_pred[:, 0:1, ...]  # Lower bound
                    pred_y[:, upper_idx:upper_idx+1, ...] = interval_pred[:, 2:3, ...]
                pred_y[:, num_quantiles//2:(num_quantiles//2)+1, ...] = interval_pred[:, 1:2, ...]

                # Process predictions for current batch
                batch_preds = pred_y[:,:,:,:,:,:].cpu()
                batch_trues = batch_y[:,:,:,:,:].cpu()
                batch_masks = batch_masks.cpu()

                batch_preds = batch_preds * batch_masks.unsqueeze(1)
                # Store raw data
                all_preds.append(batch_preds)
                all_trues.append(batch_trues)
                all_masks.append(batch_masks)
                all_inputs.append(batch_x.cpu())

                # Calculate batch metrics
                #batch_quantiles_cpu = batch_quantiles.cpu()

                batch_quantiles_cpu = torch.tensor(data_loader.dataset.quantiles, dtype=torch.float).repeat(batch_masks.shape[0], 1)
                # Pinball and MIS losses
                pinball_loss, pinball_losses = self.val_criterion(
                    batch_preds, batch_trues, batch_masks,
                    batch_quantiles_cpu, train_run=False, loss_type='quantile'
                )
                mis_loss, mis_losses = self.val_criterion(
                    batch_preds, batch_trues, batch_masks,
                    batch_quantiles_cpu, train_run=False, loss_type='mis'
                )
                single_pinball_loss.append(pinball_loss)
                single_mis_loss.append(mis_loss)
                all_pinball_losses.append(pinball_losses)
                all_mis_losses.append(mis_losses)
                # Calculate middle predictions for MAE/MSE
                middle_index = batch_quantiles.shape[1] // 2
                middle_preds = batch_preds[:, middle_index]

                # Calculate total variation
                total_var_preds = torch.abs(batch_preds[:,middle_index,1:,:,:,:] -
                                        batch_preds[:,middle_index,:-1,:,:,:])
                total_var_trues = torch.abs(batch_trues[:,1:,:,:,:] -
                                        batch_trues[:,:-1,:,:,:])

                # Sum over time dimension
                total_var_preds = total_var_preds.sum(dim=1)
                total_var_trues = total_var_trues.sum(dim=1)

                # Calculate metrics
                batch_mse_tv = MSE(total_var_preds.numpy(), total_var_trues.numpy())
                batch_mae = MAE(middle_preds.squeeze().numpy(), batch_trues.squeeze().numpy())
                batch_mse = MSE(middle_preds.squeeze().numpy(), batch_trues.squeeze().numpy())

                all_mse_tvs.append(batch_mse_tv)
                all_maes.append(batch_mae)
                all_mses.append(batch_mse)

                # Calculate coverage and MIL for each quantile pair
                batch_coverages = []
                batch_mils = []
                empirical_coverages_dict = {}
                num_quantiles = len(data_loader.dataset.quantiles)

                for j in range(num_quantiles // 2):
                    lo_idx = j
                    hi_idx = num_quantiles - 1 - j
                    coverage, mil = eval_quantiles(
                        batch_preds[:, lo_idx],
                        batch_preds[:, hi_idx],
                        batch_trues,
                        batch_masks,
                        time_step=batch_trues.shape[1]
                    )
                    alpha = 1.0 - (batch_quantiles[0, hi_idx] - batch_quantiles[0, lo_idx]).item()
                    batch_coverages.append(coverage)
                    batch_mils.append(mil)

                    closest_target_alpha = min(self.target_alphas, key=lambda k: abs(k - alpha))
                    empirical_coverages_dict[closest_target_alpha] = coverage.item()


                all_coverages.append(batch_coverages)
                all_mils.append(batch_mils)
                all_empirical_coverages.append(empirical_coverages_dict)

                if not gather_data:
                    # Calculate training metrics if not in gather_data mode
                    eval_res = {}
                    eval_res['train_loss'], eval_res['total_loss'], eval_res['mse'], \
                    eval_res['div'], eval_res['div_std'], eval_res['std'], \
                    eval_res['sum'] = self.criterion(pred_y, batch_y)

                    for k in eval_res.keys():
                        eval_res[k] = eval_res[k].cpu().numpy().reshape(1)
                    results.append(eval_res)

            prog_bar.update()
            if self.args.empty_cache:
                torch.cuda.empty_cache()

        # Combine results from all batches
        results_all = {}
        
        if gather_data:
            results_all['inputs'] = torch.cat(all_inputs, dim=0)
            results_all['preds'] = torch.cat(all_preds, dim=0)
            results_all['trues'] = torch.cat(all_trues, dim=0)
            results_all['masks'] = torch.cat(all_masks, dim=0)
        else:
            # Combine training metrics
            for k in results[0].keys():
                results_all[k] = np.concatenate([batch[k] for batch in results], axis=0)

        # all_empirical_coverages is a list of dicts with same keys. Average the values for each key and store in a single dict
        empirical_coverages_avg = {}
        for key in all_empirical_coverages[0].keys():
            empirical_coverages_avg[key] = np.mean([d[key] for d in all_empirical_coverages])
        results_all['empirical_coverages'] = empirical_coverages_avg
        # Add evaluation metrics
        # Convert list of lists to numpy array and take mean along batch dimension
        results_all["pinball_losses"] = torch.tensor(np.mean(all_pinball_losses, axis=0))
        results_all["winkler_scores"] = torch.tensor(np.mean(all_mis_losses, axis=0))
        results_all["mae"] = np.mean(all_maes)
        results_all["mse"] = np.mean(all_mses)
        results_all["mse_total_variation"] = np.mean(all_mse_tvs)

        # Average coverages and MILs across batches
        results_all["coverages"] = np.mean(all_coverages, axis=0)
        results_all["mils"] = np.mean(all_mils, axis=0)

        # Calculate final pinball and MIS loss
        results_all["pinball_loss"] = np.mean(single_pinball_loss)
        results_all["mis_loss"] = np.mean(single_mis_loss)

        return results_all

    def vali_one_epoch(self, runner, vali_loader, **kwargs):
        """Evaluate the model with val_loader.

        Args:
            runner: the trainer of methods.
            val_loader: dataloader of validation.

        Returns:
            list(tensor, ...): The list of predictions and losses.
            eval_log(str): The string of metrics.
        """
        self.model.eval()
        if self.dist and self.world_size > 1:
            results = self._dist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=False)
        else:
            results = self._nondist_forward_collect(vali_loader, len(vali_loader.dataset), gather_data=True)

        # eval_log = ""
        # for k, v in results.items():
        #     v = v.mean()
        #     if k != "loss":
        #         eval_str = f"{k}:{v.mean()}" if len(eval_log) == 0 else f", {k}:{v.mean()}"
        #         eval_log += eval_str

        return results

    def test_one_epoch(self, runner, test_loader, **kwargs):
        """Evaluate the model with test_loader.

        Args:
            runner: the trainer of methods.
            test_loader: dataloader of testing.

        Returns:
            list(tensor, ...): The list of inputs and predictions.
        """
        self.model.eval()
        if self.dist and self.world_size > 1:
            results = self._dist_forward_collect(test_loader, gather_data=True)
        else:
            results = self._nondist_forward_collect(test_loader, gather_data=True)

        return results
    def grads_one_epoch(self, runner, test_loader, **kwargs):
        """Evaluate the model with test_loader.

        Args:
            runner: the trainer of methods.
            test_loader: dataloader of testing.

        Returns:
            list(tensor, ...): The list of inputs and predictions.
        """
        self.model.eval()
        if self.dist and self.world_size > 1:
            results = self._dist_forward_collect(test_loader, gather_data=True)
        else:
            results = self._nondist_forward_grad(test_loader, gather_data=True)

        return results

    def current_lr(self) -> Union[List[float], Dict[str, List[float]]]:
        """Get current learning rates.

        Returns:
            list[float] | dict[str, list[float]]: Current learning rates of all
            param groups. If the runner has a dict of optimizers, this method
            will return a dict.
        """
        lr: Union[List[float], Dict[str, List[float]]]
        if isinstance(self.model_optim, torch.optim.Optimizer):
            lr = [group['lr'] for group in self.model_optim.param_groups]
        elif isinstance(self.model_optim, dict):
            lr = dict()
            for name, optim in self.model_optim.items():
                lr[name] = [group['lr'] for group in optim.param_groups]
        else:
            raise RuntimeError(
                'lr is not applicable because optimizer does not exist.')
        return lr

    def clip_grads(self, params, norm_type: float = 2.0):
        """ Dispatch to gradient clipping method

        Args:
            parameters (Iterable): model parameters to clip
            value (float): clipping value/factor/norm, mode dependant
            mode (str): clipping mode, one of 'norm', 'value', 'agc'
            norm_type (float): p-norm, default 2.0
        """
        if self.clip_mode is None:
            return
        if self.clip_mode == 'norm':
            torch.nn.utils.clip_grad_norm_(params, self.clip_value, norm_type=norm_type)
        elif self.clip_mode == 'value':
            torch.nn.utils.clip_grad_value_(params, self.clip_value)
        elif self.clip_mode == 'agc':
            adaptive_clip_grad(params, self.clip_value, norm_type=norm_type)
        else:
            assert False, f"Unknown clip mode ({self.clip_mode})."
