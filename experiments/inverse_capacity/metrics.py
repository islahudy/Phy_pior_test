"""Action reconstruction errors, physically meaningful strata and group uncertainty."""
import numpy as np

from physical_prior.physical_p2 import reference_strata


def strata_masks(batch):
    strata = reference_strata(batch)
    contact = batch['interval_contact']
    moving = (np.linalg.norm(batch['effect'][:,:2],axis=1) > .001) | (np.abs(batch['effect'][:,2]) > np.deg2rad(1))
    return {'all': np.ones(len(contact),bool), 'contact': contact, 'noncontact': ~contact,
            'moving_contact': contact & moving, **{k:strata == k for k in ('approach','reposition','idle')}}


def reconstruction_metrics(prediction, target, groups, masks, bootstrap_samples=1000):
    error = np.asarray(prediction,dtype=np.float64)-target
    if error.shape != target.shape or error.ndim != 3 or error.shape[1:] != (10,3) or not np.isfinite(error).all():
        raise ValueError('finite full H10x3 predictions required')
    rows = {}
    for name, mask in masks.items():
        current = error[mask]
        labels, inverse = np.unique(np.asarray(groups)[mask],return_inverse=True)
        row = {'count':len(current), 'episode_groups':len(labels)}
        if len(current):
            per_window = np.mean(current**2,axis=(1,2))
            mse = float(per_window.mean())
            sums = np.bincount(inverse,weights=per_window)
            counts = np.bincount(inverse)
            ids = np.random.default_rng(0).integers(len(labels),size=(bootstrap_samples,len(labels)))
            boot = sums[ids].sum(1)/counts[ids].sum(1)
            row.update(mse=mse,rmse=np.sqrt(mse),mae=float(np.abs(current).mean()),rmse_rad_s=1.5*np.sqrt(mse),
                       per_step_mse=np.mean(current**2,axis=(0,2)).tolist(),
                       mse_episode_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist())
        rows[name] = row
    return rows
