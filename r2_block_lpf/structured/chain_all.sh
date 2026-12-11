#!/bin/zsh
cd "$(dirname "$0")"
./chain_detail.sh; ./chain_extra.sh; ./chain_blfrerun.sh; ../chain_v3amend.sh
