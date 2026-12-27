#!/usr/bin/env python3
#
# Copyright (c) Bo Peng and the University of Texas MD Anderson Cancer Center
# Distributed under the terms of the 3-clause BSD License.
"""Data transferred between SoS and Ruby must not be run as code.

These tests run the generated statements with ruby, without a notebook.
"""
import asyncio
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from sos.utils import env

from sos_ruby.kernel import Ruby_init_statement, sos_Ruby

pytestmark = pytest.mark.skipif(
    not shutil.which('ruby'), reason='Ruby is not available')

# the payloads try to create a file called "marker"
STRINGS = [
    '',
    'plain',
    'a\'b"c',
    'O\'Brien $(touch marker) `touch marker`',
    '#{`touch marker`}} %(x)',
    ')\n`touch marker`\n%(',
    '$(run(`touch marker`)) """ $x',
    'x\\\'; system("touch marker"); %',
    'x\'; touch marker; \'',
    'x" + str(open("marker", "w")) + r"',
    'x""" + str(open("marker", "w")) + r"""',
    'line1\nline2\r\n\tend',
    'back\\slash\\n\\',
    '\x03\x04\x15touch marker\n\x1b["',
    'é中😀',
    'long \'"\\$# ' * 60,
]


@pytest.fixture(autouse=True)
def no_marker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    assert not (tmp_path / 'marker').exists(), 'data was run as code'


class Kernel:
    """The part of the SoS kernel used by the language module"""

    def __init__(self):
        self.statements = []

    async def run_cell(self, code, *args, **kwargs):
        self.statements.append(code)

    def warn(self, message):
        if str(message).startswith('Failed'):
            raise AssertionError(message)

# nmatrix does not build with recent versions of Ruby
INIT = Ruby_init_statement.replace("require 'nmatrix'", 'class NMatrix; end')
HAS_DARU = bool(shutil.which('ruby')) and subprocess.run(
    ['ruby', '-e', "require 'daru'"], capture_output=True).returncode == 0


class RubyKernel(Kernel):

    def get_response(self, code, *args, **kwargs):
        script = '\n'.join([INIT, 'require "set"', *self.statements, code])
        output = subprocess.run(['ruby', '-'], input=script, text=True,
                                capture_output=True, timeout=60, check=True).stdout
        return [('stream', {'text': output})]


def transfer_from_sos(value):
    kernel = RubyKernel()
    env.sos_dict.set('var', value)
    asyncio.run(sos_Ruby(kernel).get_vars(['var']))
    return kernel


def transfer_to_sos(kernel, name):
    return sos_Ruby(kernel).put_vars([name])[name]


@pytest.mark.skipif(not HAS_DARU, reason='daru is not available')
@pytest.mark.parametrize('value', STRINGS)
def test_string_round_trip(value):
    assert transfer_to_sos(transfer_from_sos(value), 'var') == value


@pytest.mark.skipif(not HAS_DARU, reason='daru is not available')
def test_containers():
    value = {STRINGS[4]: [STRINGS[3], {STRINGS[5]: STRINGS[9]}]}
    assert transfer_to_sos(transfer_from_sos(value), 'var') == value


@pytest.mark.parametrize('value', [
    np.array(STRINGS[3:6]),
    pd.Series(STRINGS[3:5], index=STRINGS[5:7]),
    {STRINGS[4]: {STRINGS[4]}},
    b'#{`touch marker`}',
])
def test_other_types(value):
    kernel = transfer_from_sos(value)
    subprocess.run(['ruby', '-'], input='\n'.join(['require "set"', *kernel.statements]),
                   text=True, check=True)
