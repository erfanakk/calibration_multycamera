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
- max/median final step px: 67.083 / 2.887
- max/median cam1-cam2 disagreement px: 1336.634 / 35.655
- bridge/stereo/cam1/cam2 frames: 114 / 64 / 101 / 112
- selected disagrees with best/direct evidence frames: 9
- top bad frames: 643,642,552,641,655

### 01:00-01:06 (1500-1650)
- earliest wrong stage: camera reliability
- failure type: bridge_delay|bridge_used_despite_better_observation|ground_hidden_no_evidence|source_switch_jitter|transition_jump|wrong_camera_reference
- selected source pattern: air_corrected_bridge_primary:126; ground_hidden_no_reliable_evidence:6; air_transition_stereo3d_to_bridge:4; air_stereo3d_primary:4
- switches: 11 source, 10 owner
- max/median final step px: 79.999 / 11.102
- max/median cam1-cam2 disagreement px: 1987.145 / 730.269
- bridge/stereo/cam1/cam2 frames: 130 / 10 / 6 / 31
- selected disagrees with best/direct evidence frames: 0
- top bad frames: 1512,1515,1517,1514,1516

### 02:08-02:09 (3200-3225)
- earliest wrong stage: camera reliability
- failure type: ground_hidden_no_evidence|source_switch_jitter|wrong_camera_reference
- selected source pattern: ground_cam1_only:18; ground_hidden_no_reliable_evidence:6; ground_both_agree:2
- switches: 4 source, 4 owner
- max/median final step px: 62.733 / 7.823
- max/median cam1-cam2 disagreement px: 137.913 / 135.887
- bridge/stereo/cam1/cam2 frames: 0 / 0 / 19 / 2
- selected disagrees with best/direct evidence frames: 0
- top bad frames: 3202,3210,3211,3215,3201

### 03:53-03:58 (5826-5951)
- earliest wrong stage: camera reliability
- failure type: bridge_delay|bridge_used_despite_better_observation|ground_hidden_no_evidence|source_switch_jitter|transition_jump|wrong_camera_reference
- selected source pattern: air_corrected_bridge_primary:49; air_short_gap_interpolation:10; air_transition_interpolation_to_cam2:10; air_transition_cam2_to_interpolation:10
- switches: 19 source, 14 owner
- max/median final step px: 58.920 / 15.794
- max/median cam1-cam2 disagreement px: 1206.600 / 539.036
- bridge/stereo/cam1/cam2 frames: 53 / 19 / 28 / 24
- selected disagrees with best/direct evidence frames: 18
- top bad frames: 5896,5940,5913,5914,5912
