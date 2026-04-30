# Fusion Window Diagnosis

FPS used: 25.003394
Fusion CSV: data\videos\ball_2d_map_fusion\final_outputs\fusion_final.csv
Frame diagnosis CSV: data\videos\ball_2d_map_fusion\debug_outputs\fusion_diagnosis\frame_diagnosis.csv

## Window Summary

### 00:21-00:32 (525-800)
- earliest wrong stage: camera reliability
- failure type: bridge_delay|bridge_used_despite_better_observation|ground_hidden_no_evidence|source_switch_jitter|transition_jump|wrong_camera_reference
- selected source pattern: air_corrected_bridge_primary:114; ground_both_agree:59; ground_cam1_only:35; air_short_gap_interpolation:28
- switches: 22 source, 20 owner
- max/median final step px: 70.354 / 2.865
- max/median cam1-cam2 disagreement px: 1336.634 / 35.655
- bridge/stereo/cam1/cam2 frames: 114 / 64 / 101 / 112
- selected disagrees with best/direct evidence frames: 8
- top bad frames: 643,642,655,656,552

### 01:00-01:06 (1500-1650)
- earliest wrong stage: camera reliability
- failure type: bridge_delay|bridge_used_despite_better_observation|ground_hidden_no_evidence|source_switch_jitter|transition_jump|wrong_camera_reference
- selected source pattern: air_corrected_bridge_primary:126; ground_hidden_no_reliable_evidence:6; air_transition_stereo3d_to_bridge:4; air_stereo3d_primary:4
- switches: 11 source, 10 owner
- max/median final step px: 80.000 / 11.105
- max/median cam1-cam2 disagreement px: 1987.145 / 730.269
- bridge/stereo/cam1/cam2 frames: 130 / 10 / 6 / 31
- selected disagrees with best/direct evidence frames: 0
- top bad frames: 1512,1514,1515,1516,1517

### 01:44-01:56 (2600-2900)
- earliest wrong stage: stereo/3D rejection
- failure type: bridge_delay|bridge_used_despite_better_observation|source_switch_jitter
- selected source pattern: air_corrected_bridge_primary:260; ground_both_agree:40; air_stereo3d_primary:1
- switches: 3 source, 3 owner
- max/median final step px: 31.680 / 0.612
- max/median cam1-cam2 disagreement px: 308.806 / 47.232
- bridge/stereo/cam1/cam2 frames: 260 / 40 / 95 / 40
- selected disagrees with best/direct evidence frames: 2
- top bad frames: 2885,2886,2884,2887,2883

### 02:08-02:09 (3200-3225)
- earliest wrong stage: camera reliability
- failure type: ground_hidden_no_evidence|source_switch_jitter|wrong_camera_reference
- selected source pattern: ground_cam1_only:18; ground_hidden_no_reliable_evidence:6; ground_both_agree:2
- switches: 4 source, 4 owner
- max/median final step px: 62.738 / 7.827
- max/median cam1-cam2 disagreement px: 137.913 / 135.887
- bridge/stereo/cam1/cam2 frames: 0 / 0 / 19 / 2
- selected disagrees with best/direct evidence frames: 0
- top bad frames: 3202,3210,3211,3215,3201

### 02:37-02:38 (3926-3951)
- earliest wrong stage: physical bridge
- failure type: bridge_delay|bridge_used_despite_better_observation|source_switch_jitter
- selected source pattern: air_short_gap_interpolation:11; air_corrected_bridge_primary:8; air_cam2_primary:7
- switches: 4 source, 4 owner
- max/median final step px: 15.921 / 12.066
- max/median cam1-cam2 disagreement px:  / 
- bridge/stereo/cam1/cam2 frames: 8 / 0 / 0 / 15
- selected disagrees with best/direct evidence frames: 0
- top bad frames: 3932,3926,3927,3928,3929

### 02:43-02:43 (4076-4076)
- earliest wrong stage: camera-owner/reference selection
- failure type: wrong_camera_reference
- selected source pattern: ground_cam1_only:1
- switches: 0 source, 0 owner
- max/median final step px: 3.602 / 3.602
- max/median cam1-cam2 disagreement px:  / 
- bridge/stereo/cam1/cam2 frames: 0 / 0 / 1 / 0
- selected disagrees with best/direct evidence frames: 0
- top bad frames: 4076

### 02:54-02:54 (4351-4351)
- earliest wrong stage: final selection
- failure type: unknown_needs_more_evidence
- selected source pattern: ground_both_agree:1
- switches: 0 source, 0 owner
- max/median final step px: 2.957 / 2.957
- max/median cam1-cam2 disagreement px: 52.640 / 52.640
- bridge/stereo/cam1/cam2 frames: 0 / 0 / 1 / 1
- selected disagrees with best/direct evidence frames: 0
- top bad frames: 4351

### 03:53-03:58 (5826-5951)
- earliest wrong stage: camera reliability
- failure type: bridge_delay|bridge_used_despite_better_observation|ground_hidden_no_evidence|source_switch_jitter|transition_jump|wrong_camera_reference
- selected source pattern: air_corrected_bridge_primary:49; air_short_gap_interpolation:10; air_transition_interpolation_to_cam2:10; air_transition_cam2_to_interpolation:10
- switches: 19 source, 14 owner
- max/median final step px: 58.917 / 15.791
- max/median cam1-cam2 disagreement px: 1206.600 / 539.036
- bridge/stereo/cam1/cam2 frames: 53 / 19 / 28 / 24
- selected disagrees with best/direct evidence frames: 18
- top bad frames: 5896,5840,5841,5910,5911
