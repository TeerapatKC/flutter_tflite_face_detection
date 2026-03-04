import 'dart:io';
import 'dart:math';
import 'dart:ui';

/// Singleton to record size related data
class ScreenParams {
  static late Size screenSize;
  static late Size previewSize;

  static double previewRatio =
      max(previewSize.height, previewSize.width) /
      min(previewSize.height, previewSize.width);

  /// On desktop the camera preview fills the entire screen via SizedBox.expand,
  /// so bounding boxes scale to the full screen size.
  /// On mobile the preview maintains camera aspect ratio.
  static Size get screenPreviewSize {
    if (Platform.isWindows || Platform.isMacOS || Platform.isLinux) {
      return screenSize;
    }
    return Size(screenSize.width, screenSize.width * previewRatio);
  }
}
