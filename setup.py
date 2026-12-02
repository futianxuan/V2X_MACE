# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib


from os.path import dirname, realpath
from setuptools import setup, find_packages, Distribution
from v2xvit.version import __version__


def _read_requirements_file():
    """Return the elements in requirements.txt."""
    req_file_path = '%s/requirements.txt' % dirname(realpath(__file__))
    with open(req_file_path, encoding='utf-8') as f:
        # Keep comments in requirements.txt readable without passing them to
        # setuptools as invalid requirement specifiers.
        return [line.strip() for line in f
                if line.strip() and not line.lstrip().startswith('#')]


setup(
    name='V2XViT',
    version=__version__,
    packages=find_packages(),
    url='https://github.com/ucla-mobility/OpenCDA.git',
    license='MIT',
    author='Runsheng Xu, Hao Xiang, Zhengzhong Tu',
    author_email='rxx3386@ucla.edu',
    description='An opensource pytorch framework for autonomous driving '
                'cooperative detection',
    long_description=open("README.md", encoding='utf-8').read(),
    install_requires=_read_requirements_file(),
)
