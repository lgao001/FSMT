from collections import namedtuple
import importlib
from lib.test.evaluation.data import SequenceList

DatasetInfo = namedtuple('DatasetInfo', ['module', 'class_name', 'kwargs'])

pt = "lib.test.evaluation.%sdataset"  # Useful abbreviations to reduce the clutter

dataset_dict = dict(
    hsiandfrgb=DatasetInfo(module=pt % "hsiandfrgb", class_name="HSIANDFRGBDataset", kwargs=dict(split='HSI')),
    hsi_frgb=DatasetInfo(module=pt % "hsi_rgb", class_name="HSI_RGBDataset", kwargs=dict(split='HSI-FalseColor')),
    hsi_rgb=DatasetInfo(module=pt % "hsi_rgb", class_name="HSI_RGBDataset", kwargs=dict(split='RGB')),
    hsi=DatasetInfo(module=pt % "hsi", class_name="HSIDataset", kwargs=dict(split='HSI')),

    visandfrgb=DatasetInfo(module=pt % "visandfrgb", class_name="VISANDFRGBDataset", kwargs=dict(split='VIS')),
    vis=DatasetInfo(module=pt % "vis", class_name="VISDataset", kwargs=dict(split='VIS')),
    vis_frgb=DatasetInfo(module=pt % "vis_frgb", class_name="VIS_FRGBDataset", kwargs=dict(split='VIS')),

    redandfrgb=DatasetInfo(module=pt % "redandfrgb", class_name="REDANDFRGBDataset", kwargs=dict(split='RED')),
    red=DatasetInfo(module=pt % "red", class_name="REDDataset", kwargs=dict(split='RED')),
    red_frgb=DatasetInfo(module=pt % "red_frgb", class_name="RED_FRGBDataset", kwargs=dict(split='RED_FRGB')),
    
    nirandfrgb=DatasetInfo(module=pt % "nirandfrgb", class_name="NIRANDFRGBDataset", kwargs=dict(split='NIR')),
    nir=DatasetInfo(module=pt % "nir", class_name="NIRDataset", kwargs=dict(split='NIR')),
    nir_frgb=DatasetInfo(module=pt % "nir_frgb", class_name="NIR_FRGBDataset", kwargs=dict(split='NIR_FRGB')),

    ranking_vis=DatasetInfo(module=pt % "rankingvis", class_name="rankingVISDataset", kwargs=dict(split='NIR')),
    ranking_nir=DatasetInfo(module=pt % "rankingnir", class_name="rankingNIRDataset", kwargs=dict(split='NIR')),
    ranking_rednir=DatasetInfo(module=pt % "rankingrednir", class_name="rankingRedNIRDataset", kwargs=dict(split='NIR')),

)


def load_dataset(name: str):
    """ Import and load a single dataset."""
    name = name.lower()
    dset_info = dataset_dict.get(name)
    if dset_info is None:
        raise ValueError('Unknown dataset \'%s\'' % name)

    m = importlib.import_module(dset_info.module)
    dataset = getattr(m, dset_info.class_name)(**dset_info.kwargs)  # Call the constructor
    return dataset.get_sequence_list()


def get_dataset(*args):
    """ Get a single or set of datasets."""
    dset = SequenceList()
    for name in args:
        dset.extend(load_dataset(name))
    return dset
