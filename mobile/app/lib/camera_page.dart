// Live camera: the preview frames go to the grid detector and the found
// grid is drawn over the preview. When the grid holds still for about a
// second, a full-resolution photo is taken and returned (XFile) to the
// caller, which reads it like a picked photo.

import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'ocr.dart';

class LiveCameraPage extends StatefulWidget {
  const LiveCameraPage({super.key});

  @override
  State<LiveCameraPage> createState() => _LiveCameraPageState();
}

class _LiveCameraPageState extends State<LiveCameraPage> {
  CameraController? _controller;
  String? _error;
  bool _detecting = false;
  bool _capturing = false;
  bool _autoCapture = true;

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
          final corners = d == null ? null : [for (final c in d.corners) _toDisplay(c, img.width, img.height, sensor)];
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

  /// Sensor pixel -> 0..1 on the portrait preview (the frame turned by the
  /// sensor orientation, clockwise).
  static Offset _toDisplay((double, double) p, int w, int h, int sensor) {
    final (x, y) = p;
    return switch (sensor) {
      90 => Offset((h - y) / h, x / w),
      180 => Offset((w - x) / w, (h - y) / h),
      270 => Offset(y / h, (w - x) / w),
      _ => Offset(x / w, y / h),
    };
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
      if (mounted) Navigator.pop(context, file);
    } catch (e) {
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
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: const Text('Caméra'),
        actions: [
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
                            if (shown != null) CustomPaint(painter: _QuadPainter(shown, _stable())),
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
                          child: Text(status, style: const TextStyle(color: Colors.white)),
                        ),
                        FloatingActionButton(onPressed: _capturing ? null : _capture, child: const Icon(Icons.camera)),
                      ],
                    ),
                  ),
                ],
              ),
      ),
    );
  }
}

class _QuadPainter extends CustomPainter {
  _QuadPainter(this.corners, this.stable);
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
  bool shouldRepaint(_QuadPainter old) => true;
}
