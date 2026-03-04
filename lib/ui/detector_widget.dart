import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../models/recognition.dart';
import '../models/screen_params.dart';
import '../service/detector_service.dart';
import 'box_widget.dart';
import 'stats_widget.dart';

/// [DetectorWidget] sends each frame for inference
class DetectorWidget extends StatefulWidget {
  /// Constructor
  const DetectorWidget({super.key});

  @override
  State<DetectorWidget> createState() => _DetectorWidgetState();
}

class _DetectorWidgetState extends State<DetectorWidget>
    with WidgetsBindingObserver {
  /// List of available cameras
  late List<CameraDescription> cameras;

  /// Index of the currently selected camera
  int _selectedCameraIdx = 0;

  /// Controller
  CameraController? _cameraController;

  // use only when initialized, so - not null
  CameraController get _controller => _cameraController!;

  /// Object Detector is running on a background [Isolate]. This is nullable
  /// because acquiring a [Detector] is an asynchronous operation. This
  /// value is `null` until the detector is initialized.
  Detector? _detector;
  StreamSubscription? _subscription;

  /// Timer for periodic image capture on desktop platforms
  Timer? _captureTimer;

  /// Results to draw bounding boxes
  List<Recognition>? results;

  /// Realtime stats
  Map<String, String>? stats;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initStateAsync();
  }

  void _initStateAsync() async {
    // initialize preview and CameraImage stream
    _initializeCamera();
    // Spawn a new isolate
    Detector.start().then((instance) {
      setState(() {
        _detector = instance;
        _subscription = instance.resultsStream.stream.listen((values) {
          final faces = values['recognitions'] as List<Recognition>?;
          debugPrint('[FaceDetLite-UI] Received ${faces?.length ?? 0} faces');
          setState(() {
            results = faces;
            stats = values['stats'];
          });
        });
      });
    });
  }

  /// Initializes the camera by setting [_cameraController]
  void _initializeCamera() async {
    // Dispose existing camera first (handles hot restart on Windows)
    _captureTimer?.cancel();
    if (_cameraController != null) {
      await _cameraController!.dispose();
      _cameraController = null;
    }

    cameras = await availableCameras();
    if (cameras.isEmpty) {
      debugPrint('[FaceDetLite] No cameras available');
      return;
    }

    // Attempt to prefer the front camera if setting up for the first time,
    // but here we just use the _selectedCameraIdx
    if (_selectedCameraIdx >= cameras.length) {
      _selectedCameraIdx = 0;
    }

    final selectedCamera = cameras[_selectedCameraIdx];
    debugPrint(
      '[FaceDetLite] Camera: ${selectedCamera.name}, '
      'lensDirection=${selectedCamera.lensDirection}, '
      'sensorOrientation=${selectedCamera.sensorOrientation}',
    );
    _cameraController =
        CameraController(
            selectedCamera,
            ResolutionPreset.medium,
            enableAudio: false,
          )
          ..initialize().then((_) async {
            // startImageStream is only supported on Android/iOS
            if (defaultTargetPlatform == TargetPlatform.android ||
                defaultTargetPlatform == TargetPlatform.iOS) {
              await _controller.startImageStream(onLatestImageAvailable);
            } else {
              // On desktop (Windows/macOS/Linux), use periodic takePicture
              _startPeriodicCapture();
            }
            setState(() {});

            /// previewSize is size of each image frame captured by controller
            ///
            /// 352x288 on iOS, 240p (320x240) on Android with ResolutionPreset.low
            ScreenParams.previewSize = _controller.value.previewSize!;
          });
  }

  /// Switches to the next available camera
  Future<void> _switchCamera() async {
    if (cameras.length < 2) return; // Need at least 2 cameras to switch

    // Stop processing current frames while switching
    _captureTimer?.cancel();
    if (defaultTargetPlatform == TargetPlatform.android ||
        defaultTargetPlatform == TargetPlatform.iOS) {
      _cameraController?.stopImageStream();
    }

    // Explicitly dispose and clear the controller in state so the UI
    // drops the CameraPreview widget before we re-initialize.
    final oldController = _cameraController;
    setState(() {
      _cameraController = null;
      _selectedCameraIdx = (_selectedCameraIdx + 1) % cameras.length;
    });

    if (oldController != null) {
      await oldController.dispose();
    }

    // Re-initialize with the new camera index
    _initializeCamera();
  }

  @override
  Widget build(BuildContext context) {
    // Return empty container while the camera is not initialized
    if (_cameraController == null || !_controller.value.isInitialized) {
      return const SizedBox.shrink();
    }

    return Stack(
      children: [
        // Camera preview stretches to fill the entire area
        SizedBox.expand(child: CameraPreview(_controller)),
        // Bounding boxes on top, same size as the preview
        SizedBox.expand(child: _boundingBoxes()),
        // Stats
        _statsWidget(),
        // Switch Camera Button
        if (cameras.length > 1)
          Positioned(
            top: 40,
            right: 20,
            child: FloatingActionButton(
              onPressed: _switchCamera,
              backgroundColor: Colors.white.withAlpha(150),
              child: const Icon(Icons.switch_camera, color: Colors.black87),
            ),
          ),
      ],
    );
  }

  Widget _statsWidget() => (stats != null)
      ? Align(
          alignment: Alignment.bottomCenter,
          child: Container(
            color: Colors.white.withAlpha(150),
            child: Padding(
              padding: const EdgeInsets.all(16.0),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: stats!.entries
                    .map((e) => StatsWidget(e.key, e.value))
                    .toList(),
              ),
            ),
          ),
        )
      : const SizedBox.shrink();

  /// Returns Stack of bounding boxes
  Widget _boundingBoxes() {
    if (results == null) {
      return const SizedBox.shrink();
    }
    return Stack(
      children: results!.map((box) => BoxWidget(result: box)).toList(),
    );
  }

  /// Callback to receive each frame [CameraImage] perform inference on it
  void onLatestImageAvailable(CameraImage cameraImage) async {
    _detector?.processFrame(cameraImage);
  }

  /// Periodically capture images on desktop platforms
  void _startPeriodicCapture() {
    _captureTimer?.cancel();
    _captureTimer = Timer.periodic(const Duration(milliseconds: 500), (
      _,
    ) async {
      if (_detector == null ||
          _cameraController == null ||
          !_controller.value.isInitialized) {
        return;
      }
      try {
        final xFile = await _controller.takePicture();
        final bytes = await File(xFile.path).readAsBytes();
        _detector?.processImageBytes(bytes);
        // Clean up temp file
        try {
          await File(xFile.path).delete();
        } catch (_) {}
      } catch (e) {
        debugPrint('[FaceDetLite] Capture error: $e');
      }
    });
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) async {
    switch (state) {
      case AppLifecycleState.inactive:
        if (defaultTargetPlatform == TargetPlatform.android ||
            defaultTargetPlatform == TargetPlatform.iOS) {
          _cameraController?.stopImageStream();
        }
        _captureTimer?.cancel();
        _cameraController?.dispose();
        _cameraController = null;
        _detector?.stop();
        _subscription?.cancel();
        break;
      case AppLifecycleState.resumed:
        _initStateAsync();
        break;
      default:
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _captureTimer?.cancel();
    _cameraController?.dispose();
    _detector?.stop();
    _subscription?.cancel();
    super.dispose();
  }
}
