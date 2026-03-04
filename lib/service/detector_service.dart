// Copyright 2023 The Flutter team. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:math';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as image_lib;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../models/recognition.dart';
import '../utils/image_utils.dart';

///////////////////////////////////////////////////////////////////////////////
// **WARNING:** This is not production code and is only intended to be used for
// demonstration purposes.
//
// The following Detector example works by spawning a background isolate and
// communicating with it over Dart's SendPort API. It is presented below as a
// demonstration of the feature "Background Isolate Channels" and shows using
// plugins from a background isolate. The [Detector] operates on the root
// isolate and the [_DetectorServer] operates on a background isolate.
//
// Here is an example of the protocol they use to communicate:
//
//  _________________                         ________________________
//  [:Detector]                               [:_DetectorServer]
//  -----------------                         ------------------------
//         |                                              |
//         |<---------------(init)------------------------|
//         |----------------(init)----------------------->|
//         |<---------------(ready)---------------------->|
//         |                                              |
//         |----------------(detect)--------------------->|
//         |<---------------(busy)------------------------|
//         |<---------------(result)----------------------|
//         |                 . . .                        |
//         |----------------(detect)--------------------->|
//         |<---------------(busy)------------------------|
//         |<---------------(result)----------------------|
//
///////////////////////////////////////////////////////////////////////////////

/// All the command codes that can be sent and received between [Detector] and
/// [_DetectorServer].
enum _Codes { init, busy, ready, detect, detectFile, result }

/// A command sent between [Detector] and [_DetectorServer].
class _Command {
  const _Command(this.code, {this.args});

  final _Codes code;
  final List<Object>? args;
}

/// A Simple Detector that handles object detection via Service
///
/// All the heavy operations like pre-processing, detection, ets,
/// are executed in a background isolate.
/// This class just sends and receives messages to the isolate.
class Detector {
  static const String _modelPath = 'assets/models/face_det_lite.tflite';

  Detector._(this._isolate, this._interpreter);

  final Isolate _isolate;
  late final Interpreter _interpreter;

  // To be used by detector (from UI) to send message to our Service ReceivePort
  late final SendPort _sendPort;

  bool _isReady = false;

  // // Similarly, StreamControllers are stored in a queue so they can be handled
  // // asynchronously and serially.
  final StreamController<Map<String, dynamic>> resultsStream =
      StreamController<Map<String, dynamic>>();

  /// Open the database at [path] and launch the server on a background isolate..
  static Future<Detector> start() async {
    final ReceivePort receivePort = ReceivePort();
    // sendPort - To be used by service Isolate to send message to our ReceiverPort
    final Isolate isolate = await Isolate.spawn(
      _DetectorServer._run,
      receivePort.sendPort,
    );

    final Detector result = Detector._(isolate, await _loadModel());
    receivePort.listen((message) {
      result._handleCommand(message as _Command);
    });
    return result;
  }

  static Future<Interpreter> _loadModel() async {
    final interpreterOptions = InterpreterOptions();

    // Disable XNNPACK for debugging — use CPU only
    // if (Platform.isAndroid) {
    //   interpreterOptions.addDelegate(XNNPackDelegate());
    // }

    return Interpreter.fromAsset(
      _modelPath,
      options: interpreterOptions..threads = 4,
    );
  }

  /// Starts CameraImage processing
  void processFrame(CameraImage cameraImage) {
    if (_isReady) {
      _sendPort.send(_Command(_Codes.detect, args: [cameraImage]));
    }
  }

  /// Process image from file bytes (for platforms without startImageStream)
  void processImageBytes(Uint8List bytes) {
    if (_isReady) {
      _sendPort.send(_Command(_Codes.detectFile, args: [bytes]));
    }
  }

  /// Handler invoked when a message is received from the port communicating
  /// with the database server.
  void _handleCommand(_Command command) {
    switch (command.code) {
      case _Codes.init:
        _sendPort = command.args?[0] as SendPort;
        RootIsolateToken rootIsolateToken = RootIsolateToken.instance!;
        _sendPort.send(
          _Command(_Codes.init, args: [rootIsolateToken, _interpreter.address]),
        );
      case _Codes.ready:
        _isReady = true;
        print('[FaceDetLite] Main isolate: detector is READY');
      case _Codes.busy:
        _isReady = false;
      case _Codes.result:
        _isReady = true;
        resultsStream.add(command.args?[0] as Map<String, dynamic>);
      default:
        debugPrint('Detector unrecognized command: ${command.code}');
    }
  }

  /// Kills the background isolate and its detector server.
  void stop() {
    _isolate.kill();
  }
}

/// The portion of the [Detector] that runs on the background isolate.
///
/// This is where we use the new feature Background Isolate Channels, which
/// allows us to use plugins from background isolates.
class _DetectorServer {
  /// Input size of image (width=640, height=480)
  static const int mlModelInputWidth = 640;
  static const int mlModelInputHeight = 480;

  /// Heatmap grid dimensions (input / stride)
  static const int heatmapHeight = 60;
  static const int heatmapWidth = 80;

  /// Stride between heatmap cells
  static const int stride = 8;

  /// Result confidence threshold
  static const double confidence = 0.5;

  /// NMS IoU threshold
  static const double nmsThreshold = 0.4;

  Interpreter? _interpreter;
  int _frameCount = 0;

  _DetectorServer(this._sendPort);

  final SendPort _sendPort;

  /// The main entrypoint for the background isolate sent to [Isolate.spawn].
  static void _run(SendPort sendPort) {
    print('[FaceDetLite] Background isolate started');
    ReceivePort receivePort = ReceivePort();
    final _DetectorServer server = _DetectorServer(sendPort);
    receivePort.listen((message) async {
      final _Command command = message as _Command;
      await server._handleCommand(command);
    });
    sendPort.send(_Command(_Codes.init, args: [receivePort.sendPort]));
  }

  /// Handle the [command] received from the [ReceivePort].
  Future<void> _handleCommand(_Command command) async {
    switch (command.code) {
      case _Codes.init:
        try {
          RootIsolateToken rootIsolateToken =
              command.args?[0] as RootIsolateToken;
          BackgroundIsolateBinaryMessenger.ensureInitialized(rootIsolateToken);
          _interpreter = Interpreter.fromAddress(command.args?[1] as int);

          // Debug: print interpreter tensor info
          final inputTensors = _interpreter!.getInputTensors();
          final outputTensors = _interpreter!.getOutputTensors();
          for (var t in inputTensors) {
            print(
              '[FaceDetLite] Input tensor: name=${t.name}, shape=${t.shape}, type=${t.type}',
            );
          }
          for (int i = 0; i < outputTensors.length; i++) {
            final t = outputTensors[i];
            print(
              '[FaceDetLite] Output[$i]: name=${t.name}, shape=${t.shape}, type=${t.type}',
            );
          }

          // ===== CONSTANT INPUT TEST =====
          // Run the model with a constant gray (0.5) image to verify it works
          _runConstantInputTest();

          _sendPort.send(const _Command(_Codes.ready));
          print('[FaceDetLite] Background isolate initialized successfully');
        } catch (e, stackTrace) {
          print('[FaceDetLite] ERROR in init: $e');
          print('[FaceDetLite] Stack: $stackTrace');
        }
      case _Codes.detect:
        _sendPort.send(const _Command(_Codes.busy));
        try {
          _convertCameraImage(command.args?[0] as CameraImage);
        } catch (e, stackTrace) {
          print('[FaceDetLite] ERROR in detect: $e');
          print('[FaceDetLite] Stack: $stackTrace');
        }
      case _Codes.detectFile:
        _sendPort.send(const _Command(_Codes.busy));
        try {
          _processImageBytes(command.args?[0] as Uint8List);
        } catch (e, stackTrace) {
          print('[FaceDetLite] ERROR in detectFile: $e');
          print('[FaceDetLite] Stack: $stackTrace');
        }
      default:
        debugPrint('_DetectorService unrecognized command ${command.code}');
    }
  }

  /// Run model with constant input (all 0.5) to verify outputs are reasonable
  void _runConstantInputTest() {
    try {
      print('[FaceDetLite] === CONSTANT INPUT TEST (all 0.5) ===');
      final int inputSize = mlModelInputHeight * mlModelInputWidth;
      final testInput = Float32List(inputSize);
      for (int i = 0; i < inputSize; i++) {
        testInput[i] = 0.5;
      }

      final hm = Float32List(heatmapHeight * heatmapWidth);
      final bb = Float32List(heatmapHeight * heatmapWidth * 4);
      final lm = Float32List(heatmapHeight * heatmapWidth * 10);

      final outMap = <int, Object>{0: hm.buffer, 1: bb.buffer, 2: lm.buffer};

      _interpreter!.runForMultipleInputs([testInput.buffer], outMap);

      // Print heatmap stats for constant input
      double hmMin = double.infinity, hmMax = double.negativeInfinity;
      for (int i = 0; i < hm.length; i++) {
        if (hm[i] < hmMin) hmMin = hm[i];
        if (hm[i] > hmMax) hmMax = hm[i];
      }
      print(
        '[FaceDetLite] CONST-TEST output[0] (heatmap?) range: [$hmMin, $hmMax]',
      );

      // Print bbox stats
      double bbMin = double.infinity, bbMax = double.negativeInfinity;
      for (int i = 0; i < bb.length; i++) {
        if (bb[i] < bbMin) bbMin = bb[i];
        if (bb[i] > bbMax) bbMax = bb[i];
      }
      print(
        '[FaceDetLite] CONST-TEST output[1] (bbox?) range: [$bbMin, $bbMax]',
      );

      // Print landmark stats
      double lmMin = double.infinity, lmMax = double.negativeInfinity;
      for (int i = 0; i < lm.length; i++) {
        if (lm[i] < lmMin) lmMin = lm[i];
        if (lm[i] > lmMax) lmMax = lm[i];
      }
      print(
        '[FaceDetLite] CONST-TEST output[2] (landmark?) range: [$lmMin, $lmMax]',
      );

      // Print sample values from each output center point (y=30, x=40)
      final cIdx = 30 * heatmapWidth + 40;
      print('[FaceDetLite] CONST-TEST center cell (30,40):');
      print('  heatmap=${hm[cIdx]}');
      print(
        '  bbox=[${bb[cIdx * 4]}, ${bb[cIdx * 4 + 1]}, ${bb[cIdx * 4 + 2]}, ${bb[cIdx * 4 + 3]}]',
      );
      print(
        '  landmark[0..3]=[${lm[cIdx * 10]}, ${lm[cIdx * 10 + 1]}, ${lm[cIdx * 10 + 2]}, ${lm[cIdx * 10 + 3]}]',
      );

      print('[FaceDetLite] === END CONSTANT INPUT TEST ===');
    } catch (e, stackTrace) {
      print('[FaceDetLite] CONST-TEST ERROR: $e');
      print('[FaceDetLite] Stack: $stackTrace');
    }
  }

  /// Process image from file bytes (JPEG/PNG) — used on desktop platforms
  void _processImageBytes(Uint8List bytes) {
    var preConversionTime = DateTime.now().millisecondsSinceEpoch;
    _frameCount++;
    final isDebugFrame = (_frameCount <= 3) || (_frameCount % 30 == 0);

    try {
      final image = image_lib.decodeImage(bytes);
      if (image == null) {
        print('[FaceDetLite] Failed to decode image bytes');
        return;
      }
      if (isDebugFrame) {
        print(
          '[FaceDetLite] Frame#$_frameCount file: ${image.width}x${image.height}',
        );
      }
      final results = _analyseRGBImage(image, preConversionTime, isDebugFrame);
      _sendPort.send(_Command(_Codes.result, args: [results]));
    } catch (e, stackTrace) {
      print('[FaceDetLite] ERROR in _processImageBytes: $e');
      print('[FaceDetLite] Stack: $stackTrace');
    }
  }

  void _convertCameraImage(CameraImage cameraImage) {
    var preConversionTime = DateTime.now().millisecondsSinceEpoch;
    _frameCount++;
    final isDebugFrame = (_frameCount <= 3) || (_frameCount % 30 == 0);

    if (isDebugFrame) {
      print(
        '[FaceDetLite] Frame#$_frameCount camera: ${cameraImage.width}x${cameraImage.height}, '
        'format=${cameraImage.format.group}',
      );
    }

    // ===== PATH A: Use Y channel directly from YUV420 (fast, no RGB roundtrip) =====
    if (cameraImage.format.group == ImageFormatGroup.yuv420) {
      try {
        final results = _analyseYUV420(
          cameraImage,
          preConversionTime,
          isDebugFrame,
        );
        _sendPort.send(_Command(_Codes.result, args: [results]));
      } catch (e, stackTrace) {
        print('[FaceDetLite] ERROR in _analyseYUV420: $e');
        print('[FaceDetLite] Stack: $stackTrace');
      }
      return;
    }

    // ===== PATH B: Fallback for non-YUV formats =====
    convertCameraImageToImage(cameraImage)
        .then((image) {
          if (image != null) {
            if (Platform.isAndroid) {
              image = image_lib.copyRotate(image, angle: 270);
            }
            try {
              final results = _analyseRGBImage(
                image,
                preConversionTime,
                isDebugFrame,
              );
              _sendPort.send(_Command(_Codes.result, args: [results]));
            } catch (e, stackTrace) {
              print('[FaceDetLite] ERROR in _analyseRGBImage: $e');
              print('[FaceDetLite] Stack: $stackTrace');
            }
          }
        })
        .catchError((e, stackTrace) {
          print('[FaceDetLite] ERROR in convertCameraImageToImage: $e');
        });
  }

  /// Sigmoid activation function
  static double _sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
  }

  /// Analyse directly from YUV420 camera frame using Y channel as grayscale.
  /// No rotation — raw camera frame is landscape (720x480), model expects landscape (640x480).
  Map<String, dynamic> _analyseYUV420(
    CameraImage cameraImage,
    int preConversionTime,
    bool isDebugFrame,
  ) {
    var preProcessStart = DateTime.now().millisecondsSinceEpoch;

    final yPlane = cameraImage.planes[0].bytes;
    final yRowStride = cameraImage.planes[0].bytesPerRow;
    final camW = cameraImage.width; // 720
    final camH = cameraImage.height; // 480

    // Create Float32List input [1 * 480 * 640 * 1] from Y channel
    // Nearest-neighbor resize from camW x camH → mlModelInputWidth x mlModelInputHeight
    // NO rotation — camera landscape matches model landscape expectation
    final int inputSize = mlModelInputHeight * mlModelInputWidth;
    final inputBuffer = Float32List(inputSize);
    int idx = 0;
    for (int y = 0; y < mlModelInputHeight; y++) {
      final int srcY = (y * camH) ~/ mlModelInputHeight;
      for (int x = 0; x < mlModelInputWidth; x++) {
        final int srcX = (x * camW) ~/ mlModelInputWidth;
        inputBuffer[idx++] = yPlane[srcY * yRowStride + srcX] / 255.0;
      }
    }

    var preProcessElapsedTime =
        DateTime.now().millisecondsSinceEpoch - preProcessStart;

    if (isDebugFrame) {
      print(
        '[FaceDetLite] Y-channel direct: camSize=${camW}x$camH, '
        'yRowStride=$yRowStride, '
        'input[0]=${inputBuffer[0].toStringAsFixed(4)}, '
        'center=${inputBuffer[inputSize ~/ 2].toStringAsFixed(4)}, '
        'last=${inputBuffer[inputSize - 1].toStringAsFixed(4)}',
      );
    }

    return _runInference(
      inputBuffer,
      preConversionTime,
      preProcessElapsedTime,
      camW,
      camH,
      isDebugFrame,
    );
  }

  /// Analyse from a decoded RGB image (fallback for non-YUV formats)
  Map<String, dynamic> _analyseRGBImage(
    image_lib.Image image,
    int preConversionTime,
    bool isDebugFrame,
  ) {
    var preProcessStart = DateTime.now().millisecondsSinceEpoch;

    final imageInput = image_lib.copyResize(
      image,
      width: mlModelInputWidth,
      height: mlModelInputHeight,
    );

    final int inputSize = mlModelInputHeight * mlModelInputWidth;
    final inputBuffer = Float32List(inputSize);
    int idx = 0;
    for (int y = 0; y < mlModelInputHeight; y++) {
      for (int x = 0; x < mlModelInputWidth; x++) {
        final pixel = imageInput.getPixel(x, y);
        inputBuffer[idx++] =
            (0.299 * pixel.r.toDouble() +
                0.587 * pixel.g.toDouble() +
                0.114 * pixel.b.toDouble()) /
            255.0;
      }
    }

    var preProcessElapsedTime =
        DateTime.now().millisecondsSinceEpoch - preProcessStart;

    return _runInference(
      inputBuffer,
      preConversionTime,
      preProcessElapsedTime,
      image.width,
      image.height,
      isDebugFrame,
    );
  }

  /// Run inference on a Float32List input and decode results
  Map<String, dynamic> _runInference(
    Float32List inputBuffer,
    int preConversionTime,
    int preProcessElapsedTime,
    int frameW,
    int frameH,
    bool isDebugFrame,
  ) {
    var conversionElapsedTime =
        DateTime.now().millisecondsSinceEpoch - preConversionTime;

    var inferenceTimeStart = DateTime.now().millisecondsSinceEpoch;

    // Allocate output buffers
    final heatmapBuffer = Float32List(heatmapHeight * heatmapWidth);
    final bboxBuffer = Float32List(heatmapHeight * heatmapWidth * 4);
    final landmarkBuffer = Float32List(heatmapHeight * heatmapWidth * 10);

    final outputMap = <int, Object>{
      0: heatmapBuffer.buffer,
      1: bboxBuffer.buffer,
      2: landmarkBuffer.buffer,
    };

    _interpreter!.runForMultipleInputs([inputBuffer.buffer], outputMap);

    var inferenceElapsedTime =
        DateTime.now().millisecondsSinceEpoch - inferenceTimeStart;

    // ===== Debug: check ALL output buffers =====
    if (isDebugFrame) {
      // Print output tensor names (first 3 frames only)
      if (_frameCount <= 3) {
        final outTensors = _interpreter!.getOutputTensors();
        for (int i = 0; i < outTensors.length; i++) {
          print(
            '[FaceDetLite] Output[$i]: ${outTensors[i].name} ${outTensors[i].shape}',
          );
        }
      }

      // Stats for heatmap (output 0)
      double hmMin = double.infinity, hmMax = double.negativeInfinity;
      for (int i = 0; i < heatmapBuffer.length; i++) {
        if (heatmapBuffer[i] < hmMin) hmMin = heatmapBuffer[i];
        if (heatmapBuffer[i] > hmMax) hmMax = heatmapBuffer[i];
      }
      print(
        '[FaceDetLite] out[0] range: [$hmMin, $hmMax], '
        'sigmoid(max)=${_sigmoid(hmMax).toStringAsFixed(4)}',
      );

      // Stats for bbox (output 1)
      double bbMin = double.infinity, bbMax = double.negativeInfinity;
      for (int i = 0; i < bboxBuffer.length; i++) {
        if (bboxBuffer[i] < bbMin) bbMin = bboxBuffer[i];
        if (bboxBuffer[i] > bbMax) bbMax = bboxBuffer[i];
      }
      print('[FaceDetLite] out[1] range: [$bbMin, $bbMax]');

      // Stats for landmark (output 2)
      double lmMin = double.infinity, lmMax = double.negativeInfinity;
      for (int i = 0; i < landmarkBuffer.length; i++) {
        if (landmarkBuffer[i] < lmMin) lmMin = landmarkBuffer[i];
        if (landmarkBuffer[i] > lmMax) lmMax = landmarkBuffer[i];
      }
      print('[FaceDetLite] out[2] range: [$lmMin, $lmMax]');

      // Top-5 cells in out[0]
      List<Map<String, dynamic>> topCells = [];
      for (int y = 0; y < heatmapHeight; y++) {
        for (int x = 0; x < heatmapWidth; x++) {
          final raw = heatmapBuffer[y * heatmapWidth + x];
          topCells.add({'y': y, 'x': x, 'raw': raw, 'sig': _sigmoid(raw)});
        }
      }
      topCells.sort(
        (a, b) => (b['sig'] as double).compareTo(a['sig'] as double),
      );
      print('[FaceDetLite] Top-5 out[0] cells:');
      for (var c in topCells.take(5)) {
        print(
          '  y=${c['y']}, x=${c['x']}, '
          'raw=${(c['raw'] as double).toStringAsFixed(4)}, '
          'sig=${(c['sig'] as double).toStringAsFixed(4)}',
        );
      }

      // Also check: what if output[1] is actually the heatmap?
      // Top-5 from output[1] treating first channel of each cell as score
      List<Map<String, dynamic>> topBbox = [];
      for (int y = 0; y < heatmapHeight; y++) {
        for (int x = 0; x < heatmapWidth; x++) {
          final raw = bboxBuffer[(y * heatmapWidth + x) * 4]; // first channel
          topBbox.add({'y': y, 'x': x, 'raw': raw, 'sig': _sigmoid(raw)});
        }
      }
      topBbox.sort(
        (a, b) => (b['sig'] as double).compareTo(a['sig'] as double),
      );
      print('[FaceDetLite] Top-5 out[1][..][0] (is THIS the heatmap?):');
      for (var c in topBbox.take(5)) {
        print(
          '  y=${c['y']}, x=${c['x']}, '
          'raw=${(c['raw'] as double).toStringAsFixed(4)}, '
          'sig=${(c['sig'] as double).toStringAsFixed(4)}',
        );
      }
    }

    // ===== Decode detections from heatmap + bbox =====
    List<List<double>> detections = [];

    for (int y = 0; y < heatmapHeight; y++) {
      for (int x = 0; x < heatmapWidth; x++) {
        final score = _sigmoid(heatmapBuffer[y * heatmapWidth + x]);

        if (score > confidence) {
          final bboxIdx = (y * heatmapWidth + x) * 4;
          final l = bboxBuffer[bboxIdx + 0];
          final t = bboxBuffer[bboxIdx + 1];
          final r = bboxBuffer[bboxIdx + 2];
          final b = bboxBuffer[bboxIdx + 3];

          final cx = x * stride.toDouble();
          final cy = y * stride.toDouble();

          final x1 = cx - l * stride;
          final y1 = cy - t * stride;
          final x2 = cx + r * stride;
          final y2 = cy + b * stride;

          detections.add([
            x1 / mlModelInputWidth,
            y1 / mlModelInputHeight,
            x2 / mlModelInputWidth,
            y2 / mlModelInputHeight,
            score,
          ]);

          // Will be transformed to portrait screen coords after collection
        }
      }
    }

    // ===== NMS =====
    detections.sort((a, b) => b[4].compareTo(a[4]));

    List<List<double>> finalDetections = [];
    for (var det in detections) {
      bool keep = true;
      for (var f in finalDetections) {
        final xx1 = max(det[0], f[0]);
        final yy1 = max(det[1], f[1]);
        final xx2 = min(det[2], f[2]);
        final yy2 = min(det[3], f[3]);

        final w = max(0.0, xx2 - xx1);
        final h = max(0.0, yy2 - yy1);
        final inter = w * h;

        final area1 = (det[2] - det[0]) * (det[3] - det[1]);
        final area2 = (f[2] - f[0]) * (f[3] - f[1]);

        final iou = inter / (area1 + area2 - inter + 1e-6);

        if (iou > nmsThreshold) {
          keep = false;
          break;
        }
      }
      if (keep) finalDetections.add(det);
    }

    if (isDebugFrame) {
      print(
        '[FaceDetLite] Pre-NMS: ${detections.length}, '
        'Post-NMS: ${finalDetections.length}',
      );
    }

    /// Generate recognitions — transform model coords to screen coords.
    /// On mobile (portrait screen): rotate landscape model coords to portrait.
    ///   Mapping: screen_x = 1 - model_y, screen_y = 1 - model_x
    /// On desktop (landscape screen): model coords map directly, no rotation needed.
    final bool isDesktop =
        Platform.isWindows || Platform.isMacOS || Platform.isLinux;

    List<Recognition> recognitions = [];
    for (int i = 0; i < finalDetections.length; i++) {
      var det =
          finalDetections[i]; // [L, T, R, B, score] in model landscape (normalized)

      double screenL, screenT, screenR, screenB;
      if (isDesktop) {
        // Desktop: landscape screen matches model landscape.
        // Front camera preview is mirrored (selfie), so flip X axis.
        screenL = (1.0 - det[2]).clamp(0.0, 1.0); // 1 - R
        screenT = det[1].clamp(0.0, 1.0);
        screenR = (1.0 - det[0]).clamp(0.0, 1.0); // 1 - L
        screenB = det[3].clamp(0.0, 1.0);
      } else {
        // Mobile: portrait screen — rotate 90° and mirror
        screenL = (1.0 - det[3]).clamp(0.0, 1.0); // 1 - B
        screenT = (1.0 - det[2]).clamp(0.0, 1.0); // 1 - R
        screenR = (1.0 - det[1]).clamp(0.0, 1.0); // 1 - T
        screenB = (1.0 - det[0]).clamp(0.0, 1.0); // 1 - L
      }

      recognitions.add(
        Recognition(
          i,
          'Face',
          det[4],
          Rect.fromLTRB(screenL, screenT, screenR, screenB),
        ),
      );
    }

    print('[FaceDetLite] Frame#$_frameCount faces: ${recognitions.length}');
    for (var r in recognitions) {
      print(
        '[FaceDetLite]   face#${r.id}: score=${r.score.toStringAsFixed(3)}, '
        'rect=${r.location}',
      );
    }

    var totalElapsedTime =
        DateTime.now().millisecondsSinceEpoch - preConversionTime;

    return {
      "recognitions": recognitions,
      "stats": <String, String>{
        'Faces detected:': recognitions.length.toString(),
        'Conversion time:': '${conversionElapsedTime}ms',
        'Pre-processing time:': '${preProcessElapsedTime}ms',
        'Inference time:': '${inferenceElapsedTime}ms',
        'Total prediction time:': '${totalElapsedTime}ms',
        'Frame': '${frameW} X $frameH',
      },
    };
  }
}
