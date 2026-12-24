// Photo files decoded for the OCR.

import 'dart:typed_data';
import 'dart:ui' as ui;

import 'ocr.dart';

/// About the resolution of the photos the CNN was trained on.
const maxPhotoSide = 2016;

/// Decode a photo (EXIF orientation applied by the platform codec), reduced
/// so that its longest side is at most [maxPhotoSide].
Future<(ui.Image, RgbaPhoto)> decodePhoto(Uint8List bytes) async {
  final buffer = await ui.ImmutableBuffer.fromUint8List(bytes);
  final codec = await ui.instantiateImageCodecWithSize(
    buffer,
    getTargetSize: (w, h) {
      final m = w > h ? w : h;
      if (m <= maxPhotoSide) return ui.TargetImageSize(width: w, height: h);
      return ui.TargetImageSize(width: (w * maxPhotoSide / m).round(), height: (h * maxPhotoSide / m).round());
    },
  );
  final image = (await codec.getNextFrame()).image;
  final data = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
  return (image, RgbaPhoto(data!.buffer.asUint8List(), image.width, image.height));
}
