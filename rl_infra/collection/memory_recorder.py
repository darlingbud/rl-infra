"""Compatibility entrypoint for raw-recording conversion."""
import runpy


if __name__ == '__main__':
    runpy.run_module('rl_infra.validation.collection.memory_recorder', run_name='__main__')
