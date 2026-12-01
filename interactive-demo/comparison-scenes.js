const scenes = [
  {
    "id": "motion-n3dv-flame_steak__sample03-diagonal",
    "name": "flame_steak",
    "dataset": "N3DV",
    "protocol": "diagonal",
    "cameras": [
      "cam00",
      "cam14",
      "cam15",
      "cam06",
      "cam16",
      "cam17",
      "cam07",
      "cam18"
    ],
    "times": [
      181,
      183,
      185,
      187,
      189,
      191,
      193,
      195
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "neural_3d_video/flame_steak/flame_steak__sample03",
    "cameraSource": "native LLFF down/right/back -> OpenCV right/down/forward",
    "inputLabels": [
      "cam00@000181",
      "cam14@000183",
      "cam15@000185",
      "cam06@000187",
      "cam16@000189",
      "cam17@000191",
      "cam07@000193",
      "cam18@000195"
    ],
    "playRow": 3,
    "playCol": 0
  },
  {
    "id": "n3dv-1",
    "name": "cook_spinach",
    "dataset": "N3DV",
    "cameras": [
      "cam00",
      "cam17",
      "cam16",
      "cam05",
      "cam15",
      "cam14",
      "cam04",
      "cam13"
    ],
    "times": [
      18,
      20,
      22,
      24,
      26,
      28,
      30,
      32
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "neural_3d_video/cook_spinach/cook_spinach__sample00",
    "cameraSource": "native LLFF down/right/back -> OpenCV right/down/forward",
    "protocol": "diagonal",
    "inputLabels": [
      "cam00@000018",
      "cam17@000020",
      "cam16@000022",
      "cam05@000024",
      "cam15@000026",
      "cam14@000028",
      "cam04@000030",
      "cam13@000032"
    ],
    "playRow": 3,
    "playCol": 0
  },
  {
    "id": "n3dv-scene-2",
    "name": "cut_roasted_beef",
    "dataset": "N3DV",
    "cameras": [
      "cam17",
      "cam00",
      "cam05",
      "cam03",
      "cam06",
      "cam07",
      "cam08",
      "cam18"
    ],
    "times": [
      24,
      26,
      28,
      30,
      32,
      34,
      36,
      38
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "neural_3d_video/cut_roasted_beef/cut_roasted_beef__sample00",
    "cameraSource": "native LLFF down/right/back -> OpenCV right/down/forward",
    "protocol": "diagonal",
    "inputLabels": [
      "cam17@000024",
      "cam00@000026",
      "cam05@000028",
      "cam03@000030",
      "cam06@000032",
      "cam07@000034",
      "cam08@000036",
      "cam18@000038"
    ],
    "playRow": 7,
    "playCol": 0
  },
  {
    "id": "motion-n3dv-coffee_martini__sample00-diagonal",
    "name": "coffee_martini",
    "dataset": "N3DV",
    "protocol": "diagonal",
    "cameras": [
      "cam09",
      "cam00",
      "cam16",
      "cam14",
      "cam13",
      "cam11",
      "cam18",
      "cam19"
    ],
    "times": [
      8,
      10,
      12,
      14,
      16,
      18,
      20,
      22
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "neural_3d_video/coffee_martini/coffee_martini__sample00",
    "cameraSource": "native LLFF down/right/back -> OpenCV right/down/forward",
    "inputLabels": [
      "cam09@000008",
      "cam00@000010",
      "cam16@000012",
      "cam14@000014",
      "cam13@000016",
      "cam11@000018",
      "cam18@000020",
      "cam19@000022"
    ],
    "playRow": 6,
    "playCol": 0
  },
  {
    "id": "motion-n3dv-flame_steak__sample03-multiview",
    "name": "flame_steak",
    "dataset": "N3DV",
    "protocol": "multiview",
    "cameras": [
      "cam00",
      "cam14",
      "cam15",
      "cam06",
      "cam16",
      "cam17",
      "cam07",
      "cam18"
    ],
    "times": [
      181,
      183,
      185,
      187
    ],
    "context": [
      0,
      8,
      16,
      24,
      3,
      11,
      19,
      27
    ],
    "case": "neural_3d_video/flame_steak/flame_steak__sample03",
    "cameraSource": "native LLFF down/right/back -> OpenCV right/down/forward",
    "inputLabels": [
      "cam00@000181",
      "cam15@000181",
      "cam16@000181",
      "cam07@000181",
      "cam00@000187",
      "cam15@000187",
      "cam16@000187",
      "cam07@000187"
    ],
    "playRow": 3,
    "playCol": 0
  },
  {
    "id": "motion-deepview-02_Flames__sample00-diagonal",
    "name": "02_Flames",
    "dataset": "DeepView",
    "protocol": "diagonal",
    "cameras": [
      "camera_0027",
      "camera_0013",
      "camera_0041",
      "camera_0024",
      "camera_0011",
      "camera_0002",
      "camera_0009",
      "camera_0022"
    ],
    "times": [
      116,
      118,
      120,
      122,
      124,
      126,
      128,
      130
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "deepview/02_Flames/02_Flames__sample00",
    "cameraSource": "official DeepView Rodrigues w2c; official fisheye theta polynomial -> 77.32-degree pinhole",
    "inputLabels": [
      "camera_0027@000116",
      "camera_0013@000118",
      "camera_0041@000120",
      "camera_0024@000122",
      "camera_0011@000124",
      "camera_0002@000126",
      "camera_0009@000128",
      "camera_0022@000130"
    ],
    "playRow": 7,
    "playCol": 0
  },
  {
    "id": "motion-deepview-11_Alexa_Meade_Face_Paint_2__sample01-diagonal",
    "name": "11_Alexa_Meade_Face_Paint_2",
    "dataset": "DeepView",
    "protocol": "diagonal",
    "cameras": [
      "camera_0034",
      "camera_0018",
      "camera_0009",
      "camera_0037",
      "camera_0010",
      "camera_0039",
      "camera_0024",
      "camera_0011"
    ],
    "times": [
      284,
      286,
      288,
      290,
      292,
      294,
      296,
      298
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "deepview/11_Alexa_Meade_Face_Paint_2/11_Alexa_Meade_Face_Paint_2__sample01",
    "cameraSource": "official DeepView Rodrigues w2c; official fisheye theta polynomial -> 77.32-degree pinhole",
    "inputLabels": [
      "camera_0034@000284",
      "camera_0018@000286",
      "camera_0009@000288",
      "camera_0037@000290",
      "camera_0010@000292",
      "camera_0039@000294",
      "camera_0024@000296",
      "camera_0011@000298"
    ],
    "playRow": 1,
    "playCol": 0
  },
  {
    "id": "deepview-scene-2",
    "name": "03_Dog",
    "dataset": "DeepView",
    "cameras": [
      "camera_0039",
      "camera_0012",
      "camera_0013",
      "camera_0004",
      "camera_0014",
      "camera_0044",
      "camera_0029",
      "camera_0015"
    ],
    "times": [
      47,
      49,
      51,
      53,
      55,
      57,
      59,
      61
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "deepview/03_Dog/03_Dog__sample00",
    "cameraSource": "official DeepView Rodrigues w2c; official fisheye theta polynomial -> 77.32-degree pinhole",
    "protocol": "diagonal",
    "inputLabels": [
      "camera_0039@000047",
      "camera_0012@000049",
      "camera_0013@000051",
      "camera_0004@000053",
      "camera_0014@000055",
      "camera_0044@000057",
      "camera_0029@000059",
      "camera_0015@000061"
    ],
    "playRow": 5,
    "playCol": 0
  },
  {
    "id": "motion-deepview-10_Alexa_Meade_Face_Paint_1__sample01-diagonal",
    "name": "10_Alexa_Meade_Face_Paint_1",
    "dataset": "DeepView",
    "protocol": "diagonal",
    "cameras": [
      "camera_0030",
      "camera_0016",
      "camera_0007",
      "camera_0006",
      "camera_0034",
      "camera_0008",
      "camera_0020",
      "camera_0036"
    ],
    "times": [
      751,
      753,
      755,
      757,
      759,
      761,
      763,
      765
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "deepview/10_Alexa_Meade_Face_Paint_1/10_Alexa_Meade_Face_Paint_1__sample01",
    "cameraSource": "official DeepView Rodrigues w2c; official fisheye theta polynomial -> 77.32-degree pinhole",
    "inputLabels": [
      "camera_0030@000751",
      "camera_0016@000753",
      "camera_0007@000755",
      "camera_0006@000757",
      "camera_0034@000759",
      "camera_0008@000761",
      "camera_0020@000763",
      "camera_0036@000765"
    ],
    "playRow": 6,
    "playCol": 0
  },
  {
    "id": "motion-deepview-02_Flames__sample00-multiview",
    "name": "02_Flames",
    "dataset": "DeepView",
    "protocol": "multiview",
    "cameras": [
      "camera_0027",
      "camera_0013",
      "camera_0041",
      "camera_0024",
      "camera_0011",
      "camera_0002",
      "camera_0009",
      "camera_0022"
    ],
    "times": [
      116,
      118,
      120,
      122
    ],
    "context": [
      0,
      8,
      16,
      24,
      3,
      11,
      19,
      27
    ],
    "case": "deepview/02_Flames/02_Flames__sample00",
    "cameraSource": "official DeepView Rodrigues w2c; official fisheye theta polynomial -> 77.32-degree pinhole",
    "inputLabels": [
      "camera_0027@000116",
      "camera_0041@000116",
      "camera_0011@000116",
      "camera_0009@000116",
      "camera_0027@000122",
      "camera_0041@000122",
      "camera_0011@000122",
      "camera_0009@000122"
    ],
    "playRow": 5,
    "playCol": 0
  },
  {
    "id": "pku-4",
    "name": "1080_Dance_Dunhuang_Pair_f14f15",
    "dataset": "PKU-DyMVHumans",
    "cameras": [
      "cam_25",
      "cam_26",
      "cam_27",
      "cam_16",
      "cam_15",
      "cam_14",
      "cam_13",
      "cam_12"
    ],
    "times": [
      13,
      15,
      17,
      19,
      21,
      23,
      25,
      27
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "pku_dymvhumans_part1/1080_Dance_Dunhuang_Pair_f14f15/1080_Dance_Dunhuang_Pair_f14f15__sample00",
    "cameraSource": "native MVS cams extrinsic w2c inverted; native pixel intrinsics",
    "protocol": "diagonal",
    "inputLabels": [
      "cam_25@000013",
      "cam_26@000015",
      "cam_27@000017",
      "cam_16@000019",
      "cam_15@000021",
      "cam_14@000023",
      "cam_13@000025",
      "cam_12@000027"
    ]
  },
  {
    "id": "pku-4-multiview-4times",
    "name": "1080_Dance_Dunhuang_Pair_f14f15",
    "dataset": "PKU-DyMVHumans",
    "cameras": [
      "cam_25",
      "cam_26",
      "cam_27",
      "cam_16",
      "cam_15",
      "cam_14",
      "cam_13",
      "cam_12"
    ],
    "times": [
      13,
      15,
      17,
      19
    ],
    "context": [
      0,
      8,
      16,
      24,
      3,
      11,
      19,
      27
    ],
    "case": "pku_dymvhumans_part1/1080_Dance_Dunhuang_Pair_f14f15/1080_Dance_Dunhuang_Pair_f14f15__sample00",
    "cameraSource": "native MVS cams extrinsic w2c inverted; native pixel intrinsics",
    "protocol": "multiview",
    "inputLabels": [
      "cam_25@000013",
      "cam_27@000013",
      "cam_15@000013",
      "cam_13@000013",
      "cam_25@000019",
      "cam_27@000019",
      "cam_15@000019",
      "cam_13@000019"
    ]
  },
  {
    "id": "pku-5",
    "name": "1080_Dance_Dunhuang_Single_f14",
    "dataset": "PKU-DyMVHumans",
    "cameras": [
      "cam_57",
      "cam_58",
      "cam_48",
      "cam_47",
      "cam_46",
      "cam_45",
      "cam_44",
      "cam_43"
    ],
    "times": [
      9,
      11,
      13,
      15,
      17,
      19,
      21,
      23
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "pku_dymvhumans_part1/1080_Dance_Dunhuang_Single_f14/1080_Dance_Dunhuang_Single_f14__sample00",
    "cameraSource": "native MVS cams extrinsic w2c inverted; native pixel intrinsics",
    "protocol": "diagonal",
    "inputLabels": [
      "cam_57@000009",
      "cam_58@000011",
      "cam_48@000013",
      "cam_47@000015",
      "cam_46@000017",
      "cam_45@000019",
      "cam_44@000021",
      "cam_43@000023"
    ]
  },
  {
    "id": "pku-scene-2",
    "name": "1080_Kungfu_Fan_Single_m12",
    "dataset": "PKU-DyMVHumans",
    "cameras": [
      "cam_59",
      "cam_58",
      "cam_57",
      "cam_8",
      "cam_9",
      "cam_10",
      "cam_11",
      "cam_12"
    ],
    "times": [
      46,
      48,
      50,
      52,
      54,
      56,
      58,
      60
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "pku_dymvhumans_part1/1080_Kungfu_Fan_Single_m12/1080_Kungfu_Fan_Single_m12__sample00",
    "cameraSource": "native MVS cams extrinsic w2c inverted; native pixel intrinsics",
    "protocol": "diagonal",
    "inputLabels": [
      "cam_59@000046",
      "cam_58@000048",
      "cam_57@000050",
      "cam_8@000052",
      "cam_9@000054",
      "cam_10@000056",
      "cam_11@000058",
      "cam_12@000060"
    ]
  },
  {
    "id": "pku-scene-3",
    "name": "1080_Kungfu_Weapon_Pair_m12m13",
    "dataset": "PKU-DyMVHumans",
    "cameras": [
      "cam_15",
      "cam_14",
      "cam_13",
      "cam_24",
      "cam_25",
      "cam_26",
      "cam_27",
      "cam_28"
    ],
    "times": [
      25,
      27,
      29,
      31,
      33,
      35,
      37,
      39
    ],
    "context": [
      0,
      9,
      18,
      27,
      36,
      45,
      54,
      63
    ],
    "case": "pku_dymvhumans_part1/1080_Kungfu_Weapon_Pair_m12m13/1080_Kungfu_Weapon_Pair_m12m13__sample00",
    "cameraSource": "native MVS cams extrinsic w2c inverted; native pixel intrinsics",
    "protocol": "diagonal",
    "inputLabels": [
      "cam_15@000025",
      "cam_14@000027",
      "cam_13@000029",
      "cam_24@000031",
      "cam_25@000033",
      "cam_26@000035",
      "cam_27@000037",
      "cam_28@000039"
    ]
  },
  {
    "id": "davis-scene-0",
    "name": "bear",
    "dataset": "DAVIS",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "davis/bear__sample00",
    "cameraSource": "offline full-sequence VIPE: /mnt/data_wbli/dataset/DAVIS/camera_param/bear.npz",
    "protocol": "monocular",
    "inputLabels": [
      "33",
      "35",
      "37",
      "39",
      "41",
      "43",
      "45",
      "47"
    ]
  },
  {
    "id": "davis-scene-1",
    "name": "blackswan",
    "dataset": "DAVIS",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24,
      25,
      26,
      27,
      28,
      29,
      30,
      31
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "davis/blackswan__sample00",
    "cameraSource": "offline full-sequence VIPE: /mnt/data_wbli/dataset/DAVIS/camera_param/blackswan.npz",
    "protocol": "monocular",
    "inputLabels": [
      "17",
      "19",
      "21",
      "23",
      "25",
      "27",
      "29",
      "31"
    ]
  },
  {
    "id": "davis-scene-2",
    "name": "bmx-trees",
    "dataset": "DAVIS",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "davis/bmx-trees__sample00",
    "cameraSource": "offline full-sequence VIPE: /mnt/data_wbli/dataset/DAVIS/camera_param/bmx-trees.npz",
    "protocol": "monocular",
    "inputLabels": [
      "32",
      "34",
      "36",
      "38",
      "40",
      "42",
      "44",
      "46"
    ]
  },
  {
    "id": "davis-scene-3",
    "name": "breakdance-flare",
    "dataset": "DAVIS",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      28,
      29,
      30,
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "davis/breakdance-flare__sample00",
    "cameraSource": "offline full-sequence VIPE: /mnt/data_wbli/dataset/DAVIS/camera_param/breakdance-flare.npz",
    "protocol": "monocular",
    "inputLabels": [
      "28",
      "30",
      "32",
      "34",
      "36",
      "38",
      "40",
      "42"
    ]
  },
  {
    "id": "davis-scene-4",
    "name": "camel",
    "dataset": "DAVIS",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47,
      48,
      49,
      50,
      51
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "davis/camel__sample00",
    "cameraSource": "offline full-sequence VIPE: /mnt/data_wbli/dataset/DAVIS/camera_param/camel.npz",
    "protocol": "monocular",
    "inputLabels": [
      "37",
      "39",
      "41",
      "43",
      "45",
      "47",
      "49",
      "51"
    ]
  },
  {
    "id": "davis-scene-5",
    "name": "car-roundabout",
    "dataset": "DAVIS",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      30,
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "davis/car-roundabout__sample00",
    "cameraSource": "offline full-sequence VIPE: /mnt/data_wbli/dataset/DAVIS/camera_param/car-roundabout.npz",
    "protocol": "monocular",
    "inputLabels": [
      "30",
      "32",
      "34",
      "36",
      "38",
      "40",
      "42",
      "44"
    ]
  },
  {
    "id": "dynamic_re10k-scene-0",
    "name": "1j7MOIdoeUA_clip0012",
    "dataset": "Dynamic RE10K",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynamic_re10k/1j7MOIdoeUA_clip0012__sample00",
    "cameraSource": "shared offline VGGT on selected context+target RGB; NOT ground-truth cameras; target RGB only used for offline camera estimation",
    "protocol": "monocular",
    "inputLabels": [
      "2",
      "4",
      "6",
      "8",
      "10",
      "12",
      "14",
      "16"
    ]
  },
  {
    "id": "dynamic_re10k-scene-1",
    "name": "1xir-scuXSc_clip0014",
    "dataset": "Dynamic RE10K",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynamic_re10k/1xir-scuXSc_clip0014__sample00",
    "cameraSource": "shared offline VGGT on selected context+target RGB; NOT ground-truth cameras; target RGB only used for offline camera estimation",
    "protocol": "monocular",
    "inputLabels": [
      "2",
      "4",
      "6",
      "8",
      "10",
      "12",
      "14",
      "16"
    ]
  },
  {
    "id": "dynamic_re10k-scene-2",
    "name": "5Z7Yc9rgdDA_clip0099",
    "dataset": "Dynamic RE10K",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynamic_re10k/5Z7Yc9rgdDA_clip0099__sample00",
    "cameraSource": "shared offline VGGT on selected context+target RGB; NOT ground-truth cameras; target RGB only used for offline camera estimation",
    "protocol": "monocular",
    "inputLabels": [
      "2",
      "4",
      "6",
      "8",
      "10",
      "12",
      "14",
      "16"
    ]
  },
  {
    "id": "dynamic_re10k-scene-3",
    "name": "6B0ieZl8p-8_clip0018",
    "dataset": "Dynamic RE10K",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynamic_re10k/6B0ieZl8p-8_clip0018__sample00",
    "cameraSource": "shared offline VGGT on selected context+target RGB; NOT ground-truth cameras; target RGB only used for offline camera estimation",
    "protocol": "monocular",
    "inputLabels": [
      "2",
      "4",
      "6",
      "8",
      "10",
      "12",
      "14",
      "16"
    ]
  },
  {
    "id": "dynamic_re10k-scene-4",
    "name": "7lq4iDnf2No_clip0035",
    "dataset": "Dynamic RE10K",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynamic_re10k/7lq4iDnf2No_clip0035__sample00",
    "cameraSource": "shared offline VGGT on selected context+target RGB; NOT ground-truth cameras; target RGB only used for offline camera estimation",
    "protocol": "monocular",
    "inputLabels": [
      "2",
      "4",
      "6",
      "8",
      "10",
      "12",
      "14",
      "16"
    ]
  },
  {
    "id": "dynamic_re10k-scene-5",
    "name": "9_upQytK50c_clip0025",
    "dataset": "Dynamic RE10K",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynamic_re10k/9_upQytK50c_clip0025__sample00",
    "cameraSource": "shared offline VGGT on selected context+target RGB; NOT ground-truth cameras; target RGB only used for offline camera estimation",
    "protocol": "monocular",
    "inputLabels": [
      "2",
      "4",
      "6",
      "8",
      "10",
      "12",
      "14",
      "16"
    ]
  },
  {
    "id": "dynpose-scene-0",
    "name": "049daf55-0728-45a1-bc2d-6b0a7681eb54",
    "dataset": "DynPose",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47,
      48,
      49,
      50
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynpose100k/049daf55-0728-45a1-bc2d-6b0a7681eb54__sample00",
    "cameraSource": "native DynPose camera.npz w2c inverted to OpenCV c2w; convention verified by context-only epipolar diagnostics",
    "protocol": "monocular",
    "inputLabels": [
      "36",
      "38",
      "40",
      "42",
      "44",
      "46",
      "48",
      "50"
    ]
  },
  {
    "id": "dynpose-scene-1",
    "name": "05b597b8-3365-4349-9f3c-91f1eccf3d3f",
    "dataset": "DynPose",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      28,
      29,
      30,
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynpose100k/05b597b8-3365-4349-9f3c-91f1eccf3d3f__sample00",
    "cameraSource": "native DynPose camera.npz w2c inverted to OpenCV c2w; convention verified by context-only epipolar diagnostics",
    "protocol": "monocular",
    "inputLabels": [
      "28",
      "30",
      "32",
      "34",
      "36",
      "38",
      "40",
      "42"
    ]
  },
  {
    "id": "dynpose-scene-2",
    "name": "0cb98620-d5d6-48dd-862c-8314bca7d8cc",
    "dataset": "DynPose",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47,
      48,
      49
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynpose100k/0cb98620-d5d6-48dd-862c-8314bca7d8cc__sample00",
    "cameraSource": "native DynPose camera.npz w2c inverted to OpenCV c2w; convention verified by context-only epipolar diagnostics",
    "protocol": "monocular",
    "inputLabels": [
      "35",
      "37",
      "39",
      "41",
      "43",
      "45",
      "47",
      "49"
    ]
  },
  {
    "id": "dynpose-scene-3",
    "name": "13047f49-2fb2-45fa-b0b7-dc4a45efff03",
    "dataset": "DynPose",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynpose100k/13047f49-2fb2-45fa-b0b7-dc4a45efff03__sample00",
    "cameraSource": "native DynPose camera.npz w2c inverted to OpenCV c2w; convention verified by context-only epipolar diagnostics",
    "protocol": "monocular",
    "inputLabels": [
      "32",
      "34",
      "36",
      "38",
      "40",
      "42",
      "44",
      "46"
    ]
  },
  {
    "id": "dynpose-scene-4",
    "name": "1f1b7035-13fc-49e7-a14f-f7037950751c",
    "dataset": "DynPose",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      27,
      28,
      29,
      30,
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynpose100k/1f1b7035-13fc-49e7-a14f-f7037950751c__sample00",
    "cameraSource": "native DynPose camera.npz w2c inverted to OpenCV c2w; convention verified by context-only epipolar diagnostics",
    "protocol": "monocular",
    "inputLabels": [
      "27",
      "29",
      "31",
      "33",
      "35",
      "37",
      "39",
      "41"
    ]
  },
  {
    "id": "dynpose-scene-5",
    "name": "1f63747e-d4d2-4bfa-8b27-73a6c5fa5ede",
    "dataset": "DynPose",
    "cameras": [
      "Capture trajectory"
    ],
    "times": [
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47,
      48,
      49,
      50,
      51,
      52,
      53,
      54
    ],
    "context": [
      0,
      2,
      4,
      6,
      8,
      10,
      12,
      14
    ],
    "case": "dynpose100k/1f63747e-d4d2-4bfa-8b27-73a6c5fa5ede__sample00",
    "cameraSource": "native DynPose camera.npz w2c inverted to OpenCV c2w; convention verified by context-only epipolar diagnostics",
    "protocol": "monocular",
    "inputLabels": [
      "40",
      "42",
      "44",
      "46",
      "48",
      "50",
      "52",
      "54"
    ]
  }
];
