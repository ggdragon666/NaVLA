#!/bin/bash

# ['W9YAR9qcuvN' 'bHKTDQFJxTw' 'CthA7sQNTPK' 'H8rQCnvBgo6' 'oEPjPNSPmzL' 'kA2nG18hCAr' 'XiJhRLvpKpX' 'Z2DQddYp1fn' 'ceJTwFNjqCt' 'hWDDQnSDMXb' 'xAHnY3QzFUN' 'ENiCjXWB6aQ' 'fxbzYAGkrtm' 'W16Bm4ysK8v' 'pcpn6mFqFCg' 'g7hUFVNac26' 'oStKKWkQ1id' 'iigzG1rtanx' 'WhNyDTnd9g5' 'X6Pct1msZv5' 'nGhNxKrgBPb' 'yX5efd48dLf' 'Wo6kuutE9i7' 'XYyR54sxe6b' 'sX9xad6ULKc' 'qgZhhx1MpTi' 'gjhYih4upQ9' 'wsAYBFtQaL7' 'aRKASs4e8j1' 'g8Xrdbe9fir' 'u9rPN5cHWBg' '2Pc8W48bu21' 'iLDo95ZbDJq' '8B43pG641ff' 'DBBESbk4Y3k' 'R9fYpvCUkV7' '5Kw4nGdqYtS' 'GtM3JtRvvvR' 'bdp1XNEdvmW' 'DoSbsoo4EAg' 'PE6kVEtrxtj' 'E1NrAhMoqvB' 'vDfkYo5VqEQ' 'wPLokgvCnuk' 'URjpCob8MGw' 'zUG6FL9TYeR' 'MVVzj944atG' '9h5JJxM6E5S' '3CBBjsNkhqW' 'L5QEsaVqwrY' 'VSxVP19Cdyw' 'gmuS7Wgsbrx' 'qz3829g1Lzf' 'UuwwmrTsfBN' '1xGrZPxG1Hz' 'DqJKU7YU7dA' '6YtDG3FhNvx' 'fRZhp6vWGw7' 'KjZrPggnHm8' 'xWvSkKiWQpC' 'erXNfWVjqZ8' 'qZ4B7U6XE5Y' '6HRFAUDqpTb' 'XfUxBGTFQQb' 'HkseAnWCgqk' 'HfMobPm86Xn' 'kJxT5qssH4H' 'LcAd9dhvVwh' '3XYAD64HpDr' 'v7DzfFFEpsD' 'DsEJeNPcZtE' 'PPTLa8SkUfo' 'NGyoyh91xXJ' 'u5atqC7vRCY' 'iePHCSf119p' 'HZ2iMMBsBQ9' 'YHmAkqgwe2p' 'iKFn6fzyRqs' '77mMEyxhs44' 'ZNanfzgCdm3' 'CQWES1bawee' 'LVgQNuK8vtv' '1S7LAXRdDqK' 'vLpv2VX547B' 'QN2dRqwd84J' 'h6nwVLpAKQz' 'b3WpMbPFB6q' 'JptJPosx1Z6' 'FnDDfrBZPhh' 'dQrLTxHvLXU' 'RaYrxWt5pR1' 'j6fHrce9pHR' 'fK2vEV32Lag' 'w8GiikYuFRk' 'NEVASPhcrxR' '1UnKg1rAb8A' 'JNiWU5TZLtt' 'YmWinf3mhb5' 'TSJmdttd2GV' 'U3oQjwTuMX8' 'YJDUB7hWg9h' 'ACZZiU6BXLz' 'HeSYRw7eMtG' '6imZUJGRUq4' 'DNWbUAJYsPy' 'oahi4u45xMf' 'nACV8wLu1u5' 'qk9eeNeR4vw' 'YMNvYDhK8mB' '8wJuSPJ9FXG' '4vwGX7U38Ux' 'XVSZJAtHKdi' 'j2EJhFEQGCL' 'mt9H8KcxRKD' 'HxmXPBbFCkH' 'Jfyvj3xn2aJ' '92vYG1q49FY' 'ooq3SnvC79d' '741Fdj7NLF9' 'ixTj1aTMup2' '226REUyJh2K' 'GTV2Y73Sn5t' 'RTV2n6fXB2w' 'FRQ75PjD278' 'QVAA6zecMHu' 'VoVGtfYrpuQ' 'GPyDUnjwZQy' 'S7uMvxjBVZq' 'GsQBY83r3hb' 'oPj9qMxrDEa' 'xgLmjqzoAzF']

# cd /mnt/cephfs/home/lichanghao/project/NaVLA/minavbench


scenes=(
  'S7uMvxjBVZq' 'GsQBY83r3hb' 'oPj9qMxrDEa' 'xgLmjqzoAzF' 'WhNyDTnd9g5' 'X6Pct1msZv5' 'nGhNxKrgBPb' 'yX5efd48dLf' 'Wo6kuutE9i7' 'XYyR54sxe6b' 'sX9xad6ULKc' 'qgZhhx1MpTi' 'gjhYih4upQ9' 'wsAYBFtQaL7' 'aRKASs4e8j1' 'g8Xrdbe9fir' 'u9rPN5cHWBg' '2Pc8W48bu21' 
    )


# # 获取列表长度
# list_length=${#scenes[@]}
# chunk_size=$(( (list_length + 7) / 8 ))
# # 8gpu
# for ((i = 0; i < 1; i++)); do
#     # 计算切片的起始和结束索引
#     start=$((i * chunk_size))
#     end=$((start + chunk_size - 1))
    
#     # 获取切片
#     chunk=("${scenes[@]:start:chunk_size}")
#     echo "第 $((i + 1)) 份: ${chunk[@]}"
#     # 输出切片
#     CUDA_VISIBLE_DEVICES=$i python build_datasets/save_episode_info.py --scenes_allowed $chunk &
# done
CUDA_VISIBLE_DEVICES=3 python build_datasets/save_episode_info.py --scenes_allowed "${scenes[@]}"