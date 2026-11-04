"""Reference reset frame selection independent of engine and learning algorithm."""
import torch


def sample_frames(motion, count, bin_returns, averaged_probabilities, max_return, config):
    if config.strategy == 'first_frame':
        clips=torch.randint(len(motion.clip_start),(count,),device=bin_returns.device)
        frames=motion.clip_start[clips]
        return frames,motion.frame_bin[frames]
    if config.strategy == 'uniform':
        probabilities=torch.ones_like(bin_returns)/motion.num_bins
    elif config.strategy == 'return_adaptive_v1':
        soft=torch.softmax(-config.return_temperature*bin_returns/max_return,0)
        averaged_probabilities.lerp_(soft,config.probability_ema_alpha)
        probabilities=(config.uniform_weight/motion.num_bins+config.current_weight*soft+
                       config.history_weight*averaged_probabilities/averaged_probabilities.sum())
    else:
        raise ValueError('Unsupported reset sampling strategy: '+config.strategy)
    bins=torch.multinomial(probabilities,count,replacement=True)
    start=motion.bin_start[bins]
    end=torch.minimum(start+motion.bin_frames,motion.clip_end[motion.bin_clip[bins]])
    frames=start+(torch.rand(count,device=bin_returns.device)*(end-start).float()).long()
    return frames,bins
