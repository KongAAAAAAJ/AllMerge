"""Choose one expert dataset per training run; no mixed-source sampling."""
from data_pipeline.raw_expert_dataset import RawExpertDataset


def build_expert_dataset(root, split, max_samples=None, *, data_source='trucksim',
                         trajectory_source='polynomial', include_platoon_reference=False,
                         truckdrive_options=None):
    if data_source=='trucksim':
        return RawExpertDataset(root,split=split,max_samples=max_samples,
            include_platoon_reference=include_platoon_reference,trajectory_source=trajectory_source)
    if data_source=='truckdrive':
        from data_pipeline.TruckDrive.training_dataset import TruckDriveTrainingDataset
        if trajectory_source!='observed_cab': raise ValueError('TruckDrive trajectory_source must be observed_cab')
        return TruckDriveTrainingDataset(root,split=split,max_samples=max_samples,**(truckdrive_options or {}))
    raise ValueError(f'Unknown data_source: {data_source}')
