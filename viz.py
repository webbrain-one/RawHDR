import os
import glob
import numpy as np
from PIL import Image
import torch
import scipy.io as sio
from process import process

def visualize_raw_to_srgb(mat_path, out_dir, img_name, gamma=2.2, use_demosaic=False, use_tonemapping=True, data_range=8.0):
    data = sio.loadmat(mat_path)
    input_full = np.expand_dims(data['input'], axis=0) # 1xCxHxW
    gt_full = np.expand_dims(data['gt'], axis=0)      # 1xCxHxW
    wb = data['wb']
    cam2rgb = data['cam2rgb']

    wb = torch.from_numpy(wb).float()
    cam2rgb = torch.from_numpy(cam2rgb).float()
    input_tensor = torch.from_numpy(input_full).float()
    gt_tensor = torch.from_numpy(gt_full).float()

    # Process Ground Truth
    gt_out = process(gt_tensor, wbs=wb[None], cam2rgbs=cam2rgb[None], gamma=gamma, use_demosaic=use_demosaic, use_tonemapping=use_tonemapping, data_range=data_range)[0].numpy().transpose((1, 2, 0))
    # Process Input (dark exposure)
    in_out = process(input_tensor * 3, wbs=wb[None], cam2rgbs=cam2rgb[None], gamma=gamma, use_demosaic=use_demosaic, use_tonemapping=False, data_range=data_range)[0].numpy().transpose((1, 2, 0))

    gt_img = np.clip(gt_out, 0.0, 1.0) * 255
    in_img = np.clip(in_out, 0.0, 1.0) * 255

    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(gt_img.astype(np.uint8)).save(os.path.join(out_dir, f'{img_name}_gt.png'))
    Image.fromarray(in_img.astype(np.uint8)).save(os.path.join(out_dir, f'{img_name}_input.png'))
    print(f"Visualized {img_name} -> {out_dir}")

if __name__ == '__main__':
    dataset_dir = '/data/HDR/MAT_test/'
    output_dir = './visualization_results/'

    mat_files = sorted(glob.glob(os.path.join(dataset_dir, '*.mat')))
    for mat_file in mat_files:
        img_name = os.path.splitext(os.path.basename(mat_file))[0]
        visualize_raw_to_srgb(mat_file, output_dir, img_name)
