import importlib
import os
from collections import OrderedDict
from lib.test.evaluation.environment import env_settings
import time
import cv2 as cv
import sys

from lib.utils.lmdb_utils import decode_img
from pathlib import Path
import numpy as np

import scipy.io as sio

from Hyper_eval import X2Cube
import matplotlib.pyplot as plt


def _find_false_color_frame(image_file, frame_name, nested_dir=None):
    image_path = Path(image_file)
    seq_path = image_path.parent.parent if nested_dir and image_path.parent.name == 'HSI' else image_path.parent
    seq_name = seq_path.name

    candidates = []
    if nested_dir is not None:
        candidates.append(seq_path / nested_dir / frame_name)
    candidates.extend([
        seq_path / frame_name,
        seq_path / 'FalseColor' / frame_name,
    ])

    root_path = seq_path.parent
    for suffix in ['-FalseColor', '_FalseColor', '-FRGB', '_FRGB']:
        candidates.append(Path(str(root_path) + suffix) / seq_name / frame_name)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])

def trackerlist(name: str, parameter_name: str, dataset_name: str, run_ids = None, display_name: str = None,
                result_only=False):
    """Generate list of trackers.
    args:
        name: Name of tracking method.
        parameter_name: Name of parameter file.
        run_ids: A single or list of run_ids.
        display_name: Name to be displayed in the result plots.
    """
    if run_ids is None or isinstance(run_ids, int):
        run_ids = [run_ids]
    return [Tracker(name, parameter_name, dataset_name, run_id, display_name, result_only) for run_id in run_ids]


class Tracker:
    """Wraps the tracker for evaluation and running purposes.
    args:
        name: Name of tracking method.
        parameter_name: Name of parameter file.
        run_id: The run id.
        display_name: Name to be displayed in the result plots.
    """

    def __init__(self, name: str, parameter_name: str, dataset_name: str, run_id: int = None, display_name: str = None,
                 result_only=False):
        assert run_id is None or isinstance(run_id, int)

        self.name = name
        self.parameter_name = parameter_name
        self.dataset_name = dataset_name
        self.run_id = run_id
        self.display_name = display_name

        env = env_settings()
        if self.run_id is None:
            self.results_dir = '{}/{}/{}'.format(env.results_path, 'LA-HST', self.parameter_name)
        else:
            self.results_dir = '{}/{}/{}_{:03d}'.format(env.results_path, self.name, self.parameter_name, self.run_id)
        if result_only:
            self.results_dir = '{}/{}'.format(env.results_path, self.name)

        tracker_module_abspath = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                              '..', 'tracker', '%s.py' % self.name))
        if os.path.isfile(tracker_module_abspath):
            tracker_module = importlib.import_module('lib.test.tracker.{}'.format(self.name))
            self.tracker_class = tracker_module.get_tracker_class()
        else:
            self.tracker_class = None

    def create_tracker(self, params):
        tracker = self.tracker_class(params, self.dataset_name)
        return tracker

    def run_sequence(self, seq, debug=None):
        """Run tracker on sequence.
        args:
            seq: Sequence to run the tracker on.
            visualization: Set visualization flag (None means default value specified in the parameters).
            debug: Set debug level (None means default value specified in the parameters).
            multiobj_mode: Which mode to use for multiple objects.
        """
        params = self.get_parameters()

        debug_ = debug
        if debug is None:
            debug_ = getattr(params, 'debug', 0)

        params.debug = debug_

        # Get init information
        init_info = seq.init_info()

        tracker = self.create_tracker(params)

        output = self._track_sequence(tracker, seq, init_info)
        return output

    def _track_sequence(self, tracker, seq, init_info):

        output = {'target_bbox': [],
                  'time': []}
        if tracker.params.save_all_boxes:
            output['all_boxes'] = []
            output['all_scores'] = []

        def _store_outputs(tracker_out: dict, defaults=None):
            defaults = {} if defaults is None else defaults
            for key in output.keys():
                val = tracker_out.get(key, defaults.get(key, None))
                if key in tracker_out or val is not None:
                    output[key].append(val)

        # Initialize
        image = self._read_image(seq.frames[0])
        init_info['seq_name'] = seq.name
        start_time = time.time()
        out = tracker.initialize(image, init_info)
        if out is None:
            out = {}

        prev_output = OrderedDict(out)
        init_default = {'target_bbox': init_info.get('init_bbox'),
                        'time': time.time() - start_time}
        if tracker.params.save_all_boxes:
            init_default['all_boxes'] = out['all_boxes']
            init_default['all_scores'] = out['all_scores']

        _store_outputs(out, init_default)

        for frame_num, frame_path in enumerate(seq.frames[1:], start=1):
            image = self._read_image(frame_path)

            start_time = time.time()

            info = seq.frame_info(frame_num)
            info['previous_output'] = prev_output

            out = tracker.track(image, info)
            prev_output = OrderedDict(out)
            _store_outputs(out, {'time': time.time() - start_time})

        for key in ['target_bbox', 'all_boxes', 'all_scores']:
            if key in output and len(output[key]) <= 1:
                output.pop(key)

        return output

    def run_video(self, videofilepath, optional_box=None, debug=None, visdom_info=None, save_results=False):
        """Run the tracker with the vieofile.
        args:
            debug: Debug level.
        """

        params = self.get_parameters()

        debug_ = debug
        if debug is None:
            debug_ = getattr(params, 'debug', 0)
        params.debug = debug_

        params.tracker_name = self.name
        params.param_name = self.parameter_name
        # self._init_visdom(visdom_info, debug_)

        multiobj_mode = getattr(params, 'multiobj_mode', getattr(self.tracker_class, 'multiobj_mode', 'default'))

        if multiobj_mode == 'default':
            tracker = self.create_tracker(params)

        elif multiobj_mode == 'parallel':
            tracker = MultiObjectWrapper(self.tracker_class, params, self.visdom, fast_load=True)
        else:
            raise ValueError('Unknown multi object mode {}'.format(multiobj_mode))

        assert os.path.isfile(videofilepath), "Invalid param {}".format(videofilepath)
        ", videofilepath must be a valid videofile"

        output_boxes = []

        cap = cv.VideoCapture(videofilepath)
        display_name = 'Display: ' + tracker.params.tracker_name
        cv.namedWindow(display_name, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        cv.resizeWindow(display_name, 960, 720)
        success, frame = cap.read()
        cv.imshow(display_name, frame)

        def _build_init_info(box):
            return {'init_bbox': box}

        if success is not True:
            print("Read frame from {} failed.".format(videofilepath))
            exit(-1)
        if optional_box is not None:
            assert isinstance(optional_box, (list, tuple))
            assert len(optional_box) == 4, "valid box's foramt is [x,y,w,h]"
            tracker.initialize(frame, _build_init_info(optional_box))
            output_boxes.append(optional_box)
        else:
            while True:
                # cv.waitKey()
                frame_disp = frame.copy()

                cv.putText(frame_disp, 'Select target ROI and press ENTER', (20, 30), cv.FONT_HERSHEY_COMPLEX_SMALL,
                           1.5, (0, 0, 0), 1)

                x, y, w, h = cv.selectROI(display_name, frame_disp, fromCenter=False)
                init_state = [x, y, w, h]
                tracker.initialize(frame, _build_init_info(init_state))
                output_boxes.append(init_state)
                break

        while True:
            ret, frame = cap.read()

            if frame is None:
                break

            frame_disp = frame.copy()

            # Draw box
            out = tracker.track(frame)
            state = [int(s) for s in out['target_bbox']]
            output_boxes.append(state)

            cv.rectangle(frame_disp, (state[0], state[1]), (state[2] + state[0], state[3] + state[1]),
                         (0, 255, 0), 5)

            font_color = (0, 0, 0)
            cv.putText(frame_disp, 'Tracking!', (20, 30), cv.FONT_HERSHEY_COMPLEX_SMALL, 1,
                       font_color, 1)
            cv.putText(frame_disp, 'Press r to reset', (20, 55), cv.FONT_HERSHEY_COMPLEX_SMALL, 1,
                       font_color, 1)
            cv.putText(frame_disp, 'Press q to quit', (20, 80), cv.FONT_HERSHEY_COMPLEX_SMALL, 1,
                       font_color, 1)

            # Display the resulting frame
            cv.imshow(display_name, frame_disp)
            key = cv.waitKey(1)
            if key == ord('q'):
                break
            elif key == ord('r'):
                ret, frame = cap.read()
                frame_disp = frame.copy()

                cv.putText(frame_disp, 'Select target ROI and press ENTER', (20, 30), cv.FONT_HERSHEY_COMPLEX_SMALL, 1.5,
                           (0, 0, 0), 1)

                cv.imshow(display_name, frame_disp)
                x, y, w, h = cv.selectROI(display_name, frame_disp, fromCenter=False)
                init_state = [x, y, w, h]
                tracker.initialize(frame, _build_init_info(init_state))
                output_boxes.append(init_state)

        # When everything done, release the capture
        cap.release()
        cv.destroyAllWindows()

        if save_results:
            if not os.path.exists(self.results_dir):
                os.makedirs(self.results_dir)
            video_name = Path(videofilepath).stem
            base_results_path = os.path.join(self.results_dir, 'video_{}'.format(video_name))

            tracked_bb = np.array(output_boxes).astype(int)
            bbox_file = '{}.txt'.format(base_results_path)
            np.savetxt(bbox_file, tracked_bb, delimiter='\t', fmt='%d')


    def get_parameters(self):
        """Get parameters."""
        param_module = importlib.import_module('lib.test.parameter.{}'.format(self.name))
        params = param_module.parameters(self.parameter_name)
        return params

    def _read_image(self, image_file: str):
        if isinstance(image_file, str):
            # zyh
            if self.dataset_name.lower() == 'hsi':
                image = sio.loadmat(image_file)
                img = image['image']
                img = (img-img.min())/(img.max()-img.min())*255 
                return img
            elif self.dataset_name.lower() == 'hsiandfrgb':

                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [4, 4], [4, 4], 16)
                hsi = image.astype(np.uint8)

                frame_id = Path(image_file).stem
                frgb_seq_path = _find_false_color_frame(image_file, '{}.jpg'.format(frame_id), 'HSI-FalseColor')
                image1 = cv.imread(frgb_seq_path)
                if image1 is None:
                    raise FileNotFoundError(f"False-color frame not found: {frgb_seq_path}")
                frgb = cv.cvtColor(image1, cv.COLOR_BGR2RGB)
                hsi_frgb = cv.merge((hsi, frgb))
                return hsi_frgb
            elif self.dataset_name.lower() == 'visandfrgb':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [4, 4], [4, 4], 16)
                hsi = image.astype(np.uint8)
                frame_id = Path(image_file).stem
                frgb_seq_path = _find_false_color_frame(image_file, '{}.jpg'.format(frame_id))
                image1 = cv.imread(frgb_seq_path)
                if image1 is None:
                    raise FileNotFoundError(f"False-color frame not found: {frgb_seq_path}")
                frgb = cv.cvtColor(image1, cv.COLOR_BGR2RGB)
                hsi_frgb = cv.merge((hsi, frgb))
                
                return hsi_frgb
            elif self.dataset_name.lower() == 'redandfrgb':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [4, 4], [4, 4], 16)
                hsi = image.astype(np.uint8)
                hsi = hsi[:, :, :15]
                frame_id = Path(image_file).stem
                frgb_seq_path = _find_false_color_frame(image_file, '{}.jpg'.format(frame_id))
                image1 = cv.imread(frgb_seq_path)
                if image1 is None:
                    raise FileNotFoundError(f"False-color frame not found: {frgb_seq_path}")
                frgb = cv.cvtColor(image1, cv.COLOR_BGR2RGB)
                hsi_frgb = cv.merge((hsi, frgb))
                
                return hsi_frgb
            elif self.dataset_name.lower() == 'nirandfrgb':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [5, 5], [5, 5], 25)
                hsi = image.astype(np.uint8)
                frame_id = Path(image_file).stem
                frgb_seq_path = _find_false_color_frame(image_file, '{}.jpg'.format(frame_id))
                image1 = cv.imread(frgb_seq_path)
                if image1 is None:
                    raise FileNotFoundError(f"False-color frame not found: {frgb_seq_path}")
                frgb = cv.cvtColor(image1, cv.COLOR_BGR2RGB)
                hsi_frgb = cv.merge((hsi, frgb))
                
                return hsi_frgb
            elif self.dataset_name.lower() == 'ranking_vis':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [4, 4], [4, 4], 16)
                hsi = image.astype(np.uint8)
                frame_id = Path(image_file).stem
                frgb_seq_path = _find_false_color_frame(image_file, '{}.jpg'.format(frame_id))
                image1 = cv.imread(frgb_seq_path)
                if image1 is None:
                    raise FileNotFoundError(f"False-color frame not found: {frgb_seq_path}")
                frgb = cv.cvtColor(image1, cv.COLOR_BGR2RGB)

                hsi_frgb = cv.merge((hsi, frgb))
                
                return hsi_frgb
            elif self.dataset_name.lower() == 'ranking_nir':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [5, 5], [5, 5], 25)
                hsi = image.astype(np.uint8)
                frame_id = Path(image_file).stem
                frgb_seq_path = _find_false_color_frame(image_file, '{}.jpg'.format(frame_id))
                image1 = cv.imread(frgb_seq_path)
                if image1 is None:
                    raise FileNotFoundError(f"False-color frame not found: {frgb_seq_path}")
                frgb = cv.cvtColor(image1, cv.COLOR_BGR2RGB)
                hsi_frgb = cv.merge((hsi, frgb))
                
                return hsi_frgb
            elif self.dataset_name.lower() == 'ranking_rednir':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [4, 4], [4, 4], 16)
                hsi = image.astype(np.uint8)
                hsi = hsi[:, :, :15]
                frame_id = Path(image_file).stem
                frgb_seq_path = _find_false_color_frame(image_file, '{}.jpg'.format(frame_id))
                image1 = cv.imread(frgb_seq_path)
                if image1 is None:
                    raise FileNotFoundError(f"False-color frame not found: {frgb_seq_path}")
                frgb = cv.cvtColor(image1, cv.COLOR_BGR2RGB)
                hsi_frgb = cv.merge((hsi, frgb))
                
                return hsi_frgb
            elif self.dataset_name.lower() == 'vis':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [4, 4], [4, 4], 16)
                image = image.astype(np.uint8)
                return image
            elif self.dataset_name.lower() == 'red':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [4, 4], [4, 4], 16)
                image = image.astype(np.uint8)
                image = image[:, :, :15]
                return image
            elif self.dataset_name.lower() == 'nir':
                img = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                image = X2Cube(img, [5, 5], [5, 5], 25)
                image = image.astype(np.uint8)
                return image
            else:
                im = cv.imread(image_file, cv.IMREAD_UNCHANGED)
                return cv.cvtColor(im, cv.COLOR_BGR2RGB)
        elif isinstance(image_file, list) and len(image_file) == 2:
            return decode_img(image_file[0], image_file[1])
        else:
            raise ValueError("type of image_file should be str or list")

