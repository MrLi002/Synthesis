"""Prepare a temporary version for testing, or explicitly install just two files."""
from pathlib import Path
from contextlib import contextmanager
import argparse
import hashlib
import os
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = ROOT / 'train_model.py'
CORR = ROOT / 'models/correlation.py'
BACKUP = ROOT / '.flow-perf-backup'
FLAGS = """    p.add_argument('--flow_corr', choices=('orig', 'row', 'full'), default='row')
    p.add_argument('--flow_log_every', type=int, default=50)
    p.add_argument('--flow_sync_each', action='store_true', help='Read loss on every step for comparison')
"""
MARK = '# CBM Flow profiling v1'


def digest(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()


def replace_once(text, src, dst):
    if text.count(src) != 1:
        raise SystemExit('训练入口版本不匹配，请对照 train_model.py 检查 ' + src)
    return text.replace(src, dst, 1)


def prepare():
    src = TRAIN.read_text(encoding='utf8')
    old = CORR.read_text(encoding='utf8')
    new = (HERE/'correlation.py').read_text(encoding='utf8')
    if MARK in src:
        if old.strip() != new.strip():
            raise SystemExit('已安装版本的相关性代码与本包不同，停止操作。')
        return src, old
    if digest(old) not in ('93eebbfb810f3b84b6dabbd9d5d8617c133fbbee6fff8d02564b77e3adc5eb6e',
                           '95baf9170bbe3c75110d23f954de1368178205b65a5fd676166145ff6a51a3ab'):
        raise SystemExit('本地 correlation.py 有其他修改。请核对差异，未覆盖文件。')
    start = src.index('        summed = 0.0')
    end = src.index('        record = {', start)
    if digest(src[start:end]) != '8d01e99ec2d251b6abd11f2e8da60563e3a05182068553dc98866608d2892a3d':
        raise SystemExit('训练循环与支持版本不同，请对照 loop.txt，未修改任何文件。')
    src = src[:start] + (HERE/'loop.txt').read_text(encoding='utf8') + src[end:]
    src = replace_once(src, 'import argparse\n', 'import argparse\nfrom contextlib import nullcontext\n' + MARK + '\n')
    src = replace_once(src, '    return p\n', FLAGS + '    return p\n')
    src = replace_once(src, 'def train(args):', '''def train(args, probe=None):
    if not 1 <= args.flow_log_every <= 10000:
        raise ValueError('--flow_log_every must be between 1 and 10000')''')
    compile(src, str(TRAIN), 'exec')
    compile(new, str(CORR), 'exec')
    return src, new


@contextmanager
def staging():
    src, new = prepare()
    with tempfile.TemporaryDirectory(prefix='cbm-flow-src-') as tmp:
        folder = Path(tmp)
        (folder/'train_model.py').write_text(src, encoding='utf8')
        # Copy only Python code, never data or checkpoints.
        for p in (ROOT/'models').rglob('*.py'):
            target = folder/p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
        (folder/'models/__init__.py').touch()
        (folder/'models/correlation.py').write_text(new, encoding='utf8')
        yield folder


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        temp = Path(f.name)
    try:
        shutil.copymode(path, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action', choices=['check','install','restore'])
    action=p.parse_args().action
    files = [TRAIN,CORR]
    if action=='restore':
        if not (BACKUP/'complete').exists():
            raise SystemExit('未找到完整的代码备份。')
        for f in files:
            if f.read_bytes() not in [(BACKUP/f.name).read_bytes(),(BACKUP/(f.name+'.new')).read_bytes()]:
                raise SystemExit('检测到安装后的其他修改，请手动合并，未覆盖 ' + str(f))
        for f in files:
            atomic(f,(BACKUP/f.name).read_bytes())
        # Retain backups under a unique name.
        import time
        BACKUP.rename(ROOT/('.flow-perf-restored-' + str(time.time_ns())))
        print('已恢复旧版源码，训练文件不变。')
        return
    src, new=prepare()
    if action=='check':
        print('入口及相关性模块兼容。未写入模型或训练文件。')
        return
    if MARK in TRAIN.read_text(encoding='utf8'):
        print('此版本已安装。')
        return
    if BACKUP.exists():
        raise SystemExit('已存在备份，请先检查 ' + str(BACKUP))
    BACKUP.mkdir()
    for f,text in zip(files,[src,new]):
        shutil.copy2(f,BACKUP/f.name)
        (BACKUP/(f.name+'.new')).write_bytes(text.encode())
    (BACKUP/'complete').touch()
    try:
        for f in files:
            atomic(f,(BACKUP/(f.name+'.new')).read_bytes())
    except BaseException:
        for f in files:
            atomic(f,(BACKUP/f.name).read_bytes())
        raise
    print('已安装 train_model.py 和 models/correlation.py，备份在', BACKUP)


if __name__=='__main__':
    main()
