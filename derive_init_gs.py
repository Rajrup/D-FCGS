import os
import sys
import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description='Derive initial 3DGS from multi-camera videos.')
    parser.add_argument('--dataset_dir', type=str, required=True, help='Base directory containing multi-camera videos.')
    parser.add_argument('--output_dir', type=str, default=None, help='Base output directory (defaults to dataset_dir).')
    parser.add_argument('--scene_list', nargs='*', default=None, help='List of scene names to process.')
    parser.add_argument('--iterations', type=int, default=4000, help='Training iterations for frame 0.')
    parser.add_argument('--densify_until_iter', type=int, default=3000, help='Densify until iteration.')
    parser.add_argument('--port', type=int, default=6009, help='GUI port (vary per GPU worker to avoid collisions).')
    parser.add_argument('--no_eval', action='store_true', help='Disable --eval (not recommended; leaks test view).')
    
    args = parser.parse_args()
    
    dataset_dir = args.dataset_dir
    output_base = args.output_dir if args.output_dir is not None else dataset_dir
    scene_list = os.listdir(dataset_dir) if args.scene_list is None else args.scene_list
    for scene in scene_list:
        scene_dir = os.path.join(dataset_dir, scene)
        out_scene_dir = os.path.join(output_base, scene)
        cmd = [
            sys.executable, '3DGStream/train.py',
            '-m', f'{out_scene_dir}/frame000000/gs',
            '-s', f'{scene_dir}/frame000000',
            '--iterations', str(args.iterations),
            '--densify_until_iter', str(args.densify_until_iter),
            '--sh_degree', '3',
            '--images', 'images',
            '--port', str(args.port),
        ]
        if not args.no_eval:
            cmd.append('--eval')
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()