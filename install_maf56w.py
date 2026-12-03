"""Install an isolated 56-W project from the existing Synapse project."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def install(package, source, destination):
    package, source, destination = (Path(p).resolve() for p in (package, source, destination))
    if destination == source or source in destination.parents or destination == package or package in destination.parents:
        raise ValueError('Choose a separate destination outside the source project and package')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'56-W destination already exists: {destination}')
    for name in ('utils.py', 'configs/config_setting_synapse.py', 'datasets/dataset.py',
                 'data/Synapse/lists/lists_Synapse/train.txt',
                 'data/Synapse/lists/lists_Synapse/test_vol.txt'):
        if not (source / name).is_file():
            raise FileNotFoundError(f'Missing source project file: {source / name}')
    manifest = json.loads((package / 'PACKAGE_MANIFEST.json').read_text())
    if manifest.get('experiment') != '56-W':
        raise ValueError('This installer expects a 56-W package')
    for name, expected in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Invalid package path: {name}')
        path = package / relative
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Package checksum mismatch: {name}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.maf56w_install_', dir=destination.parent) as tmp:
        stage = Path(tmp) / 'project'
        stage.mkdir()
        shutil.copy2(source / 'utils.py', stage / 'utils.py')
        for folder in ('configs', 'datasets'):
            for path in (source / folder).rglob('*.py'):
                target = stage / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        for folder in ('data', 'pre_trained_weights'):
            if (source / folder).is_dir():
                (stage / folder).symlink_to((source / folder).resolve(), target_is_directory=True)
        for name in (*manifest['files'], 'PACKAGE_MANIFEST.json'):
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(package / name, target)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f'56-W destination already exists: {destination}')
        stage.rename(destination)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', required=True, type=Path, help='Existing VM-UNet/Synapse project')
    parser.add_argument('--destination', type=Path, help='New 56-W project directory')
    args = parser.parse_args()
    source = args.project_root.resolve()
    destination = args.destination or source.with_name(source.name + '_maf56w')
    print('Installed 56-W in', install(Path(__file__).parent, source, destination))
