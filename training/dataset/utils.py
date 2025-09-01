import numpy as np

def get_dataset(args, mode):
    
    if args.dimension == '3d':
        if args.dataset == 'kits':
            from .dim3.dataset_kits import KidneyDataset
            return KidneyDataset(args, mode=mode)

            



