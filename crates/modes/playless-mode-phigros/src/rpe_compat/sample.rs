//! Built-in sample RPE chart JSON and `extra.json` fixtures for migration tests.

pub fn sample_rpe_chart_json() -> &'static str {
    r#"{
  "META": {
    "RPEVersion": 170,
    "name": "Playless Built-in Showcase",
    "composer": "PhiZone",
    "charter": "Playless Clean-Room",
    "level": "IN Lv.14",
    "offset": 0
  },
  "BPMList": [
    { "startTime": [0, 0, 1], "bpm": 140.0 },
    { "startTime": [8, 0, 1], "bpm": 175.0 }
  ],
  "judgeLineList": [
    {
      "zOrder": 0,
      "isCover": 1,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [4, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 },
            { "startTime": [4, 0, 1], "endTime": [8, 0, 1], "start": 0.0, "end": -70.0, "easingType": 6 },
            { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": -70.0, "end": 0.0, "easingType": 6 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [4, 0, 1], "start": -240.0, "end": -240.0, "easingType": 1 },
            { "startTime": [4, 0, 1], "endTime": [8, 0, 1], "start": -240.0, "end": -180.0, "easingType": 2 },
            { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": -180.0, "end": -240.0, "easingType": 2 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [4, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 },
            { "startTime": [4, 0, 1], "endTime": [8, 0, 1], "start": 0.0, "end": -8.0, "easingType": 6 },
            { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": -8.0, "end": 0.0, "easingType": 6 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 160.0, "end": 255.0, "easingType": 2 },
            { "startTime": [1, 0, 1], "endTime": [16, 0, 1], "start": 255.0, "end": 255.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": 10.0, "end": 10.0, "easingType": 1 },
            { "startTime": [8, 0, 1], "endTime": [10, 0, 1], "start": 10.0, "end": 13.0, "easingType": 2 },
            { "startTime": [10, 0, 1], "endTime": [16, 0, 1], "start": 13.0, "end": 13.0, "easingType": 1 }
          ]
        }
      ],
      "extended": {
        "inclineEvents": [
          { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 12.0, "end": 12.0, "easingType": 1 }
        ],
        "scaleXEvents": [
          { "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.6, "end": 1.0, "easingType": 2 }
        ]
      },
      "notes": [
        { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": -240.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 240.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [2, 0, 1], "endTime": [2, 0, 1], "positionX": -120.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [2, 1, 2], "endTime": [2, 1, 2], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 3, "startTime": [3, 0, 1], "endTime": [3, 0, 1], "positionX": 140.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 2, "startTime": [4, 0, 1], "endTime": [6, 0, 1], "positionX": -160.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 1, "startTime": [5, 0, 1], "endTime": [5, 0, 1], "positionX": 180.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 3, "startTime": [6, 1, 2], "endTime": [6, 1, 2], "positionX": 80.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 1, "startTime": [8, 0, 1], "endTime": [8, 0, 1], "positionX": -260.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 3, "startTime": [8, 0, 1], "endTime": [8, 0, 1], "positionX": 260.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 2, "startTime": [9, 0, 1], "endTime": [11, 0, 1], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [12, 0, 1], "endTime": [12, 0, 1], "positionX": -150.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [12, 1, 2], "endTime": [12, 1, 2], "positionX": 150.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "father": 0,
      "rotateWithFather": true,
      "zOrder": 1,
      "isCover": 1,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 440.0, "end": 440.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": 0.0, "end": 12.0, "easingType": 6 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 210.0, "end": 210.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 9.0, "end": 9.0, "easingType": 1 }
          ]
        }
      ],
      "skewControl": [
        { "x": 0.0, "easing": 1, "skew": 0.0 },
        { "x": 600.0, "easing": 2, "skew": 0.08 }
      ],
      "notes": [
        { "type": 1, "startTime": [3, 0, 1], "endTime": [3, 0, 1], "positionX": -220.0, "above": 2, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [7, 0, 1], "endTime": [7, 0, 1], "positionX": 220.0, "above": 2, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "zOrder": 2,
      "isCover": 0,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": -360.0, "end": -360.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 90.0, "end": 90.0, "easingType": 1 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 0.0, "end": 200.0, "easingType": 2 },
            { "startTime": [2, 0, 1], "endTime": [16, 0, 1], "start": 200.0, "end": 200.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 8.0, "end": 8.0, "easingType": 1 }
          ]
        }
      ],
      "extended": {
        "colorEvents": [
          { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": [130, 210, 255], "end": [255, 225, 160], "easingType": 6 }
        ]
      },
      "notes": [
        { "type": 1, "startTime": [10, 0, 1], "endTime": [10, 0, 1], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "zOrder": 3,
      "isCover": 1,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 360.0, "end": 360.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": -90.0, "end": -90.0, "easingType": 1 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 0.0, "end": 200.0, "easingType": 2 },
            { "startTime": [2, 0, 1], "endTime": [16, 0, 1], "start": 200.0, "end": 200.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 8.0, "end": 8.0, "easingType": 1 }
          ]
        }
      ],
      "notes": [
        { "type": 3, "startTime": [11, 0, 1], "endTime": [11, 0, 1], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "zOrder": 5,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 270.0, "end": 270.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 255.0, "end": 255.0, "easingType": 1 }
          ],
          "speedEvents": []
        }
      ],
      "extended": {
        "textEvents": [
          { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": "%P%140", "end": "%P%175", "easingType": 4 },
          { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": "PLAYLESS", "end": "PLAYLESS PHIGROS", "easingType": 2 }
        ]
      },
      "notes": []
    }
  ]
}"#
}

pub fn sample_extra_json() -> &'static str {
    r#"{
  "effects": [
    {
      "start": [0, 0, 1],
      "end": [16, 0, 1],
      "shader": "vignette",
      "global": false,
      "vars": {
        "extend": 0.25,
        "radius": 14.0,
        "color": [8, 12, 24, 255]
      }
    },
    {
      "start": [7, 1, 2],
      "end": [9, 0, 1],
      "shader": "chromatic",
      "global": true,
      "vars": {
        "power": [
          { "startTime": [7, 1, 2], "endTime": [8, 0, 1], "start": 0.0, "end": 0.015, "easingType": 2 },
          { "startTime": [8, 0, 1], "endTime": [9, 0, 1], "start": 0.015, "end": 0.0, "easingType": 3 }
        ],
        "sampleCount": 5
      }
    }
  ]
}"#
}
