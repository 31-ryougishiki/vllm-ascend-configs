#!/bin/bash
cd /workspace/dsv41-kv-stages
export MMC_META_CONFIG_PATH=$PWD/meta.conf
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib:$LD_LIBRARY_PATH
exec python3 -uc 'from memcache_hybrid import MetaService; MetaService.main()'
