import os
import argparse
import subprocess
import sys

orig_cwd = os.getcwd()
gs_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '3DGStream'))
os.chdir(gs_dir)
sys.path.insert(0, gs_dir)

def main():
    parser = argparse.ArgumentParser(description='Derive subsequent 3DGS frames from multi-camera videos.')
    parser.add_argument('--dataset_dir', type=str, required=True, help='Base directory containing multi-camera videos.')
    parser.add_argument('--output_dir', type=str, default=None, help='Base output directory (defaults to dataset_dir).')
    parser.add_argument('--scene_list', nargs='*', default=None, help='List of scene names to process.')
    parser.add_argument('--start_frame', type=int, default=1, help='Start frame index (inclusive).')
    parser.add_argument('--end_frame', type=int, default=299, help='End frame index (inclusive).')
    parser.add_argument('--first_load_iteration', type=int, default=4000, help='Iteration to load for the initial frame.')
    parser.add_argument('--ntc_path', type=str, default=None, help='Optional explicit NTC warmup checkpoint path.')
    
    args = parser.parse_args()
    
    dataset_dir = os.path.abspath(args.dataset_dir)
    output_base = os.path.abspath(args.output_dir) if args.output_dir is not None else dataset_dir
    scene_list = os.listdir(dataset_dir) if args.scene_list is None else args.scene_list
    s = args.start_frame
    e = args.end_frame
    first_load_iteration = args.first_load_iteration
    for scene in scene_list:
        scene_dir = os.path.join(dataset_dir, scene)
        out_scene_dir = os.path.join(output_base, scene)
        init_model_dir = (
            os.path.join(out_scene_dir, 'frame000000', 'gs')
            if s == 1
            else os.path.join(out_scene_dir, f'frame{s - 1:06d}', 'gs')
        )
        ntc_path = args.ntc_path or os.path.join(out_scene_dir, f'{scene}_ntc_params_F_4.pth')

        cmd = [
            sys.executable, 'train_frames.py',
            '--read_config',
            '--config_path', 'configs/cfg_args.json',
            '-o', out_scene_dir,
            '-m', init_model_dir,
            '-v', scene_dir,
            '--image', 'images',
            '--first_load_iteration', str(first_load_iteration),
            '--ntc_path', ntc_path,
            '--frame_start', str(s),
            '--frame_end', str(e + 1),
            '--sh_degree', '3',
            '--eval',
        ]
        subprocess.run(cmd, check=True)
if __name__ == "__main__":
    main()
    os.chdir(orig_cwd)