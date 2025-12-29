import glob
import cv2
import os
import numpy as np
import torch
import random
import SimpleITK as sitk
import nibabel as nib
from itertools import chain
from .augment import transforms
from .utils import get_slice_builder
from torch.utils.data import ConcatDataset
from .cmsr_dataset import AbstractHDF5Dataset
from scipy.ndimage import gaussian_filter
from .get_util import get_logger
logger = get_logger('TrainingSetup')

# set the global param for shape, dirty but working
shape_1 = [0,0]

class MyDict(dict):
    def __init__(self, *args, **kwargs):
        super(MyDict, self).__init__(*args, **kwargs)
    
    def __getitem__(self, name):
        # ensure name is int
        if isinstance(name, int):
            item = super(MyDict, self).__getitem__(name)
            item = np.load(item) if isinstance(item, str) else item
            # resize to (shape_1, shape_1)
            # if item.shape[0] != self.shape[1] or item.shape[1] != self.shape[2]:
            if item.shape[0] != 512 or item.shape[1] != 512:
                # item = cv2.resize(item.astype('float'), self.shape[1:], interpolation=cv2.INTER_LINEAR)
                item = cv2.resize(item.astype('float'), (512, 512), interpolation=cv2.INTER_LINEAR)
                # item = np.rot90(item, 3, (0,1))
                item = np.flip(item, 0)
                item = np.flip(item, 1)
            return np.expand_dims(item, axis=0)
        if isinstance(name, tuple):
            # slice
            assert isinstance(name[0], slice)
            out_list = []
            for idx in range(name[0].start, name[0].stop):
                item = self.__getitem__(idx)[:, name[1].start:name[1].stop, name[2].start:name[2].stop]
                out_list.append(item)
            return np.concatenate(out_list, axis=0)

    def __setitem__(self, name, value):
        super(MyDict, self).__setitem__(name, value)
        if isinstance(name, int):
            try:
                z_num = self.shape[0] + 1
            except AttributeError:
                z_num = 1
                self.ndim = 3
            #self.shape = (z_num, shape_1[0], shape_1[1])
            self.shape = (z_num, 512, 512) # for total segmentor

class StandardLowdoseDataset(AbstractHDF5Dataset):
    """
    Implementation of the HDF5 dataset which loads the data from all of the H5 files into the memory.
    Fast but might consume a lot of memory.
    """

    def __init__(self, file_path,
                 data,
                 phase,
                 slice_builder_config,
                 transformer_config,
                 raw_internal_path_in=('raw'),
                 raw_internal_path_out=('raw'),
                 input_score_path=('input_score'),
                 output_score_path=('output_score'),
                 rand_output=False,
                 cat_inputs=False,
                 thickness=(),
                 slice_num=1,
                 mirror_padding=None,
                 global_normalization=True,
                 preload=False,):
        """
        :param file_path: path to H5 file containing raw data as well as labels and per pixel weights (optional)
        :param phase: 'train' for training, 'val' for validation, 'test' for testing; data augmentation is performed
            only during the 'train' phase
        :para'/home/adrian/workspace/ilastik-datasets/VolkerDeconv/train'm slice_builder_config: configuration of the SliceBuilder
        :param transformer_config: data augmentation configuration
        :param raw_internal_path_in (list): input H5 internal path to the raw dataset
        :param raw_internal_path_out (list): output H5 internal path to the raw dataset
        :param rand_output (bool): whether randomly select the output modality
        :param cat_inputs (bool): whether concatenate the input modalities
        :param thickness (list): the thickness of the input
        :param slice_num (int): the number of slices to use
        :param global_normalization (bool): whether use global normalization
        """
        assert phase in ['train', 'val', 'test']
        self.cat_inputs = cat_inputs
        self.phase = phase
        self.file_path = file_path
        self.raw_internal_path_in = raw_internal_path_in
        self.raw_internal_path_out = raw_internal_path_out
        self.input_score_path = input_score_path
        self.output_score_path = output_score_path
        self.rand_output = rand_output
        self.raw_internal_path = raw_internal_path = list(set(self.raw_internal_path_in + self.raw_internal_path_out))
        self.thickness = thickness
        self.slice_num = slice_num
        self.mirror_padding = None

        input_file = self.create_h5_file(data)
        self.raw = input_file
        # if preload and phase=='test':
        #     data = self.raw[raw_internal_path_in[-1]]
        #     out_data = np.zeros(data.shape)
        #     for idx in range(out_data.shape[0]):
        #         out_data[idx:idx+1] = np.copy(data[idx])
        #     self.raw[raw_internal_path_in[-1]] = out_data

        # if self.mirror_padding == 'dynamic' and phase=='test':
        #     # only used during inference
        #     data = self.raw[raw_internal_path_in[-1]]
        #     target_shape = slice_builder_config['patch_shape']
        #     x_pad = round((target_shape[1] - data.shape[1] + 1) / 2) if target_shape[1] > data.shape[1] else 0
        #     y_pad = round((target_shape[2] - data.shape[2] + 1) / 2) if target_shape[2] > data.shape[2] else 0
        #     padding = ((0,0), (x_pad, x_pad), (y_pad, y_pad))
        #     data = np.pad(data, pad_width=padding, mode='constant', constant_values=-1024)
        #     self.mirror_padding = (0, x_pad, y_pad)
        #     self.raw[raw_internal_path_in[-1]] = data
            

        if global_normalization:
            stats = calculate_stats(self.raw)
        else:
            stats = {'pmin': None, 'pmax': None, 'mean': None, 'std': None}

        # normalize the shape to (256, 256)
        
        self.transformer = transforms.Transformer(transformer_config, stats)
        # print(self.raw[raw_internal_path[-1]].shape)
        slice_builder = get_slice_builder(self.raw[raw_internal_path[-1]], None,
                                          None, slice_builder_config)

        self.raw_slices = slice_builder.raw_slices

        self.patch_count = len(self.raw_slices)
        # self.score_divide = self.patch_count // len(self.raw[output_score_path[0]])
        # logger.info(f'Number of patches: {self.patch_count}')
    
    def __getitem__(self, idx):
        if self.phase != 'test':
            data_dict = super().__getitem__(idx)
            # data_dict['input_score'] = self.raw[self.input_score_path[0]][idx // self.score_divide]
            # data_dict['output_score'] = self.raw[self.output_score_path[0]][idx // self.score_divide]
            return data_dict
        else:
            return super().__getitem__(idx)
    
    @classmethod
    def create_datasets(cls, dataset_config, phase):
        phase_config = dataset_config['train'] if phase == 'train' else dataset_config['test']

        # load data augmentation configuration
        transformer_config = phase_config['transformer']
        # load slice builder config
        slice_builder_config = phase_config['slice_builder']
        # load files to process
        file_paths = phase_config['file_paths']
        score_list_input = phase_config['score_list_input']
        score_list_output = phase_config['score_list_output']

        # file_paths may contain both files and directories; if the file_path is a directory all H5 files inside
        # are going to be included in the final file_paths
        prefix = phase_config.get('prefix', '.npy')
        file_paths = cls.traverse_npy_paths(file_paths, score_list_input, score_list_output, prefix)

        datasets = []
        for subject_name in file_paths['input']:
            try:
                # logger.info(f'Loading {phase} set from: case_{subject_name}...')
                # each_dict = {'input': file_paths['input'][subject_name], 'output': file_paths['output'][subject_name], 'input_score': file_paths['input_score'][subject_name], 'output_score': file_paths['output_score'][subject_name]}
                each_dict = {'input': file_paths['input'][subject_name], 'output': file_paths['output'][subject_name]}
                
                dataset = cls(file_path=subject_name,
                              data=each_dict,
                              phase=phase,
                              slice_builder_config=slice_builder_config,
                              transformer_config=transformer_config,
                              raw_internal_path_in=dataset_config.get('raw_internal_path_in', ['input']),
                              raw_internal_path_out=dataset_config.get('raw_internal_path_out', ['output']),
                              input_score_path=dataset_config.get('input_score_path', ['input_score']),
                              output_score_path=dataset_config.get('output_score_path', ['output_score']),
                              rand_output=dataset_config.get('rand_output', False),
                              cat_inputs=dataset_config.get('cat_inputs', False),
                              thickness=dataset_config.get('thickness', ()),
                              slice_num=dataset_config.get('slice_num', 1),
                              mirror_padding=dataset_config.get('mirror_padding', None),
                              global_normalization=dataset_config.get('global_normalization', None),
                              preload=dataset_config.get('preload', False))
                datasets.append(dataset)
            except Exception:
                logger.error(f'Skipping {phase} set: case_{subject_name}', exc_info=True)
        return datasets

    @staticmethod
    def traverse_npy_paths(file_paths, score_list_input, score_list_output, prefix=''):
        out_dict = {'input': {}, 'output': {}, 'input_score': {}, 'output_score': {}}
        if score_list_output is not None:
            shape = None
            for file_idx, file_path in enumerate(score_list_output):
                with open(file_path, 'r') as f:
                    lines_out = f.readlines()
                with open(score_list_input[file_idx], 'r') as f:
                    lines = f.readlines()

                for i, line in enumerate(lines_out):
                    if '.npy' not in line: continue
                    subject_path_out = line.strip().split(': ')[0]
                    slice_name = subject_path_out.split('/')[-1]
                    idx = int(slice_name.split('_')[-1].split('.')[0])
                    subject = slice_name.replace(f'_{idx}.npy', '')
                    if shape is None:
                        shape = np.load(subject_path_out).shape
                        shape_1[0] = shape[0]
                        shape_1[1] = shape[1]
                    if subject not in out_dict['input']:
                        out_dict['input'][subject] = MyDict()
                        out_dict['output'][subject] = MyDict()
                        out_dict['input_score'][subject] = {}
                        out_dict['output_score'][subject] = {}
                    out_dict['input'][subject][idx] = lines[i].strip().split(': ')[0]
                    out_dict['output'][subject][idx] = subject_path_out
                    out_dict['input_score'][subject][idx] = float(lines[i].strip().split(': ')[1]) // 5 # within range [0,4]
                    out_dict['output_score'][subject][idx] = float(line.strip().split(': ')[1]) // 5
        else:
            shape = None
            for file_idx, file_path in enumerate(file_paths):
                for slice_name in os.listdir(file_path):
                    if prefix not in slice_name: continue
                    if prefix == '.npy':
                        idx = int(slice_name.split('_')[-1].split('.')[0])
                        subject = os.path.join(file_path, slice_name.replace(f'_{idx}.npy', ''))
                        subject_path_in = os.path.join(file_path, slice_name)
                        if shape is None:
                            shape = np.load(subject_path_in).shape
                            shape_1[0] = shape[0]
                            shape_1[1] = shape[1]
                        if subject not in out_dict['input']:
                            out_dict['input'][subject] = MyDict()
                            out_dict['output'][subject] = MyDict()
                            out_dict['input_score'][subject] = {}
                            out_dict['output_score'][subject] = {}
                        out_dict['input'][subject][idx] = subject_path_in
                        out_dict['output'][subject][idx] = subject_path_in.replace('/input/', '/output/')
                        out_dict['input_score'][subject][idx] = 3
                        out_dict['output_score'][subject][idx] = 4
                    elif prefix == '':
                        ldct_img = sitk.ReadImage(os.path.join(file_path, slice_name, f'{slice_name}_input.nii.gz'))
                        ldct_img = sitk.GetArrayFromImage(ldct_img)
                        ndct_img = sitk.ReadImage(os.path.join(file_path, slice_name, f'{slice_name}_output.nii.gz'))
                        ndct_img = sitk.GetArrayFromImage(ndct_img)
                        shape = ldct_img.shape
                        shape_1[0] = shape[1]
                        shape_1[1] = shape[2]
                        for idx in range(ldct_img.shape[0]):
                            subject = slice_name
                            if subject not in out_dict['input']:
                                out_dict['input'][subject] = MyDict()
                                out_dict['output'][subject] = MyDict()
                                out_dict['input_score'][subject] = {}
                                out_dict['output_score'][subject] = {}
                            out_dict['input'][subject][idx] = ldct_img[idx]
                            out_dict['output'][subject][idx] = ndct_img[idx]
                            out_dict['input_score'][subject][idx] = 3
                            out_dict['output_score'][subject][idx] = 4

        return out_dict
    
    def create_h5_file(self, file_path):
        return file_path

class GuidedLowdoseDataset(StandardLowdoseDataset):
    def __init__(self, file_path,
                 data,
                 phase,
                 slice_builder_config,
                 transformer_config,
                 raw_internal_path_in=('raw'),
                 raw_internal_path_out=('raw'),
                 input_score_path=('input_score'),
                 output_score_path=('output_score'),
                 rand_output=False,
                 cat_inputs=False,
                 thickness=(),
                 slice_num=1,
                 mirror_padding=None,
                 global_normalization=True,
                 preload=False):
        super(GuidedLowdoseDataset, self).__init__(file_path, data, phase, slice_builder_config, transformer_config, raw_internal_path_in, raw_internal_path_out, input_score_path, output_score_path, rand_output, cat_inputs, thickness, slice_num, mirror_padding, global_normalization, preload)
        self.slice_diverse_multiply = ((512 - slice_builder_config['patch_shape'][1]) // slice_builder_config['stride_shape'][1] + 1) * ((512 - slice_builder_config['patch_shape'][2]) // slice_builder_config['stride_shape'][2] + 1)
        self.use_extra_raw_transform = 'extra_raw' in transformer_config
    
    def __getitem__(self, idx):
        if idx >= len(self):
            raise StopIteration

        # determine the thickness
        if len(self.thickness)>0:
            if self.phase == 'train':
                thickness = random.choice(self.thickness)
            else:
                thickness = self.thickness[0]
        else:
            thickness = -1

        # determine the output modality
        if self.phase == 'train' and self.rand_output:
            modality_B = random.choice(self.raw_internal_path_out)
        else:
            modality_B = self.raw_internal_path_out[-1]
        if self.cat_inputs:
            modality_As = [x for x in self.raw_internal_path_in if x != modality_B]
        else:
            modality_As = [self.raw_internal_path_in[0]]
        
        # get the slice for a given index 'idx'
        raw_idx = self.raw_slices[idx]
        data_dict = {}
        raw_transform = self.transformer.raw_transform()
        idx_A = idx
        data_A = []
        raw_idx_As = []
        for modality_A in modality_As:
            for posi_idx in range(self.slice_num):
                posi = idx_A + thickness * (posi_idx + 1 - (self.slice_num + 1) // 2) * self.slice_diverse_multiply
                if posi < 0 or posi > self.patch_count - 1:
                    raw_idx_As.append(None)
                else:
                    raw_idx_As.append(self.raw_slices[posi])
            for slice_idx in raw_idx_As:
                if slice_idx is not None:
                    raw_transform = self.transformer.raw_transform()
                    data_A.append(raw_transform(self.raw[modality_A][slice_idx]))
                else:
                    data_A.append(raw_transform(np.zeros(self.raw[modality_A][self.raw_slices[0]].shape)))
        data_dict['in'] = torch.cat(data_A)

        # get guided data
        data_A_guide = []
        data_B_guide = []
        raw_idx_As = []
        for modality_A in modality_As:
            if self.phase != 'test':
                guide_posi = -10000
                while idx + guide_posi*self.slice_diverse_multiply < 0 or idx + guide_posi*self.slice_diverse_multiply > self.patch_count - 1:
                    guide_posi = random.randint(-4, 4) # adjacent 4 slices
            else:
                guide_posi = 0
            raw_idx_As.append(self.raw_slices[idx + guide_posi*self.slice_diverse_multiply])

            for slice_idx in raw_idx_As:
                if self.use_extra_raw_transform:
                    raw_transform = self.transformer.extra_raw_transform(keep_seed=False)
                else:
                    raw_transform = self.transformer.raw_transform()
                data_A_guide.append(raw_transform(self.raw[modality_A][slice_idx]))
                if self.use_extra_raw_transform:
                    raw_transform = self.transformer.extra_raw_transform(keep_seed=False)
                else:
                    raw_transform = self.transformer.raw_transform()
                data_B_guide.append(raw_transform(self.raw[modality_B][slice_idx]))

        data_dict['guide_in'] = torch.cat(data_A_guide)
        data_dict['guide_gt'] = torch.cat(data_B_guide)

        if self.phase != 'test':
            raw_transform = self.transformer.raw_transform()
            data_dict['gt'] = raw_transform(self.raw[modality_B][self.raw_slices[idx]])
        else:
            data_dict['indices'] = raw_idx
            
        data_dict['lq_path'] = data_dict['gt_path'] = self.file_path
        
        return data_dict

class LowdoseDataset(ConcatDataset):
    def __init__(self, opt, phase='test'):
        train_datasets = StandardLowdoseDataset.create_datasets(opt, phase=phase)
        super(LowdoseDataset, self).__init__(train_datasets)

class LowdoseGuideDataset(ConcatDataset):
    def __init__(self, opt, phase='test'):
        train_datasets = GuidedLowdoseDataset.create_datasets(opt, phase=phase)
        super(LowdoseGuideDataset, self).__init__(train_datasets)