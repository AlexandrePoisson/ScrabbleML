// Live camera: the preview frames go to the grid detector and the found
// grid is drawn over the preview. When the grid holds still for about a
// second, a full-resolution photo is taken and returned (XFile) to the
// caller, which reads it like a picked photo.
//
// Shooting mode ([LiveCameraPage.onPhoto]): the camera stays open and every
// press on the button hands over one more photo, grid found or not.

import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'ocr.dart';
import 'settings.dart';

class LiveCameraPage extends StatefulWidget {
  const LiveCameraPage({super.key, this.onPhoto, this.onNewBoard});

  /// Shooting mode: called with every photo, which is then its to delete.
  final Future<void> Function(XFile photo)? onPhoto;

  /// Shooting mode: tiles were added, the next photos show another board.
  final VoidCallback? onNewBoard;

  @override
  State<LiveCameraPage> createState() => _LiveCameraPageState();
}

class _LiveCameraPageState extends State<LiveCameraPage> {
  CameraController? _controller;
  String? _error;
  bool _detecting = false;
  bool _capturing = false;
  late bool _autoCapture = widget.onPhoto == null && settings.autoCapture;

  /// Photos taken in shooting mode: in all, and of the current board.
  int _taken = 0;
  int _takenOfBoard = 0;

  /// Last detections, corners normalised to the displayed (portrait)
  /// preview: 0..1 in both axes. null entries: no board in that frame.
  final List<List<Offset>?> _recent = [];
  List<Offset>? _shown;
  int _lastMs = 0;
  bool _lastTracked = false;
  FrameDetector? _detector;

  /// Last corners in frame pixels (sensor orientation), to follow the grid.
  List<(double, double)>? _previous;

  @override
  void initState() {
    super.initState();
    SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
    _start();
  }

  @override
  void dispose() {
    SystemChrome.setPreferredOrientations([]);
    _detector?.dispose();
    _detector = null;
    final c = _controller;
    _controller = null;
    if (c != null) {
      if (c.value.isStreamingImages) c.stopImageStream().catchError((_) {});
      c.dispose();
    }
    super.dispose();
  }

  Future<void> _start() async {
    try {
      _detector = await FrameDetector.start();
      final cams = await availableCameras();
      final back = cams.firstWhere((c) => c.lensDirection == CameraLensDirection.back, orElse: () => cams.first);
      final c = CameraController(
        back,
        ResolutionPreset.veryHigh,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      await c.initialize();
      await c.setFlashMode(FlashMode.off);
      if (!mounted) {
        c.dispose();
        return;
      }
      setState(() => _controller = c);
      await c.startImageStream(_onFrame);
    } catch (e) {
      setState(() => _error = 'Caméra indisponible : $e');
    }
  }

  void _onFrame(CameraImage img) {
    final detector = _detector;
    if (detector == null || _detecting || _capturing || img.planes.length < 3) return;
    _detecting = true;
    final sensor = _controller?.description.sensorOrientation ?? 90;
    final frame = YuvFrame(
      Uint8List.fromList(img.planes[0].bytes),
      Uint8List.fromList(img.planes[1].bytes),
      Uint8List.fromList(img.planes[2].bytes),
      img.width,
      img.height,
      img.planes[0].bytesPerRow,
      img.planes[1].bytesPerRow,
      img.planes[1].bytesPerPixel ?? 1,
    );
    detector
        .detect(frame, previous: _previous)
        .then((d) {
          if (!mounted) return;
          final corners = d == null ? null : [for (final c in d.corners) frameToDisplay(c, img.width, img.height, sensor)];
          _previous = d?.corners;
          setState(() {
            _lastMs = d == null ? 0 : d.micros ~/ 1000;
            _lastTracked = d?.tracked ?? false;
            _shown = corners;
            _recent.add(corners);
            if (_recent.length > 3) _recent.removeAt(0);
          });
          if (_autoCapture && _stable()) _capture();
        })
        .catchError((Object e) {
          if (mounted) setState(() => _error = 'Erreur de détection : $e');
        })
        .whenComplete(() => _detecting = false);
  }

  /// The last 3 frames all found the board, and no corner moved more than
  /// 1.5 % of the preview between them.
  bool _stable() {
    if (_recent.length < 3 || _recent.any((r) => r == null)) return false;
    for (var i = 1; i < _recent.length; i++) {
      for (var k = 0; k < 4; k++) {
        if ((_recent[i]![k] - _recent[i - 1]![k]).distance > 0.015) return false;
      }
    }
    return true;
  }

  Future<void> _capture() async {
    final c = _controller;
    if (c == null || _capturing) return;
    setState(() => _capturing = true);
    try {
      if (c.value.isStreamingImages) await c.stopImageStream();
      final file = await c.takePicture();
      final onPhoto = widget.onPhoto;
      if (onPhoto == null) {
        if (mounted) Navigator.pop(context, file);
        return;
      }
      await onPhoto(file);
      if (!mounted) return;
      _recent.clear();
      setState(() {
        _taken++;
        _takenOfBoard++;
        _shown = null;
        _capturing = false;
      });
      await c.startImageStream(_onFrame);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = 'Photo impossible : $e';
        _capturing = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = _controller;
    final shown = _shown;
    final status = _capturing
        ? 'Photo…'
        : shown == null
        ? 'Cadre le plateau entier'
        : _autoCapture
        ? 'Plateau ${_lastTracked ? 'suivi' : 'trouvé'} ($_lastMs ms) : ne bouge plus'
        : 'Plateau ${_lastTracked ? 'suivi' : 'trouvé'} ($_lastMs ms)';
    final series = widget.onPhoto != null;
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: Text(series ? 'Prise de vue ($_taken)' : 'Caméra'),
        actions: [
          if (!series)
            Row(
              children: [
                const Text('Auto'),
                Switch(value: _autoCapture, onChanged: (v) => setState(() => _autoCapture = v)),
              ],
            ),
        ],
      ),
      body: SafeArea(
        child: _error != null
            ? Center(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(_error!, style: const TextStyle(color: Colors.white)),
                ),
              )
            : c == null || !c.value.isInitialized
            ? const Center(child: CircularProgressIndicator())
            : Column(
                children: [
                  Expanded(
                    child: Center(
                      child: AspectRatio(
                        // The preview is shown in portrait.
                        aspectRatio: 1 / c.value.aspectRatio,
                        child: Stack(
                          fit: StackFit.expand,
                          children: [
                            CameraPreview(c),
                            if (shown != null) CustomPaint(painter: QuadPainter(shown, _stable())),
                          ],
                        ),
                      ),
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.all(12),
                    child: Row(
                      children: [
                        Expanded(
                          child: series
                              ? _seriesInfo(shown != null)
                              : Text(status, style: const TextStyle(color: Colors.white)),
                        ),
                        const SizedBox(width: 12),
                        FloatingActionButton(onPressed: _capturing ? null : _capture, child: const Icon(Icons.camera)),
                      ],
                    ),
                  ),
                ],
              ),
      ),
    );
  }

  Widget _seriesInfo(bool found) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          _capturing
              ? 'Photo…'
              : '$_takenOfBoard vue(s) de ce plateau${found ? ', grille trouvée' : ''}. '
                    'Change d\'angle et de distance entre deux photos.',
          style: const TextStyle(color: Colors.white),
        ),
        TextButton.icon(
          style: TextButton.styleFrom(
            foregroundColor: Colors.lightGreenAccent,
            disabledForegroundColor: Colors.white38,
            padding: EdgeInsets.zero,
          ),
          onPressed: _capturing || _takenOfBoard == 0
              ? null
              : () {
                  widget.onNewBoard?.call();
                  setState(() => _takenOfBoard = 0);
                },
          icon: const Icon(Icons.extension_rounded),
          label: const Text('Des lettres ont été posées'),
        ),
      ],
    );
  }
}

/// Sensor pixel -> 0..1 on the portrait preview (the frame turned by the
/// sensor orientation, clockwise).
Offset frameToDisplay((double, double) p, int w, int h, int sensor) {
  final (x, y) = p;
  return switch (sensor) {
    90 => Offset((h - y) / h, x / w),
    180 => Offset((w - x) / w, (h - y) / h),
    270 => Offset(y / h, (w - x) / w),
    _ => Offset(x / w, y / h),
  };
}

/// Four corners (0..1 on the preview) and the lines between them.
class QuadPainter extends CustomPainter {
  QuadPainter(this.corners, this.stable);
  final List<Offset> corners;
  final bool stable;

  @override
  void paint(Canvas canvas, Size size) {
    final p = [for (final c in corners) Offset(c.dx * size.width, c.dy * size.height)];
    final paint = Paint()
      ..color = stable ? Colors.greenAccent : Colors.yellowAccent
      ..strokeWidth = 3
      ..style = PaintingStyle.stroke;
    canvas.drawPath(Path()..addPolygon(p, true), paint);
    for (final c in p) {
      canvas.drawCircle(c, 8, paint);
    }
  }

  @override
  bool shouldRepaint(QuadPainter old) => true;
}
