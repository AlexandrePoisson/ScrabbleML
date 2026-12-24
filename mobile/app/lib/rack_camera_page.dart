// Live camera on the player's rack: every frame is searched for the rack and
// read, the letters are shown under the preview. A full rack read twice the
// same way is returned by itself; the button returns what is shown (fewer
// than 7 tiles, or a letter to fix by hand in the text field).

import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'camera_page.dart' show QuadPainter, frameToDisplay;
import 'ocr.dart';

const rackSize = 7;

/// Below this probability a letter is shown as unsure. It is also the share
/// of the readings of a frame that agree on the letter: 3 out of 4 is enough.
const _sure = 0.7;

/// Decides when the frames read so far settle what is on the rack.
class RackAgreement {
  RackReading? _shown;
  int _same = 0;
  int _missed = 0;

  /// Last reading, kept while the rack is lost for a frame or two.
  RackReading? get shown => _shown;

  /// A full rack, read twice in a row with every letter sure.
  bool get settled => _same >= 2;

  void add(RackReading? r) {
    if (r == null) {
      _same = 0;
      if (++_missed > 2) _shown = null;
      return;
    }
    _missed = 0;
    final sure = r.letters.length == rackSize && r.probs.every((p) => p >= _sure);
    _same = !sure
        ? 0
        : _same > 0 && r.letters == _shown?.letters
        ? _same + 1
        : 1;
    _shown = r;
  }
}

class RackCameraPage extends StatefulWidget {
  const RackCameraPage({super.key});

  @override
  State<RackCameraPage> createState() => _RackCameraPageState();
}

class _RackCameraPageState extends State<RackCameraPage> {
  CameraController? _controller;
  RackFinder? _finder;
  String? _error;
  bool _reading = false;
  bool _done = false;
  final _agreement = RackAgreement();
  List<Offset>? _corners;

  @override
  void initState() {
    super.initState();
    SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
    _start();
  }

  @override
  void dispose() {
    SystemChrome.setPreferredOrientations([]);
    _finder?.dispose();
    _finder = null;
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
      // The letters of a rack make no word: no dictionary.
      final finder = await RackFinder.start(await OcrModel.load(dictionary: null));
      if (!mounted) return finder.dispose();
      _finder = finder;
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
      if (mounted) setState(() => _error = 'Caméra indisponible : $e');
    }
  }

  Future<void> _onFrame(CameraImage img) async {
    final finder = _finder;
    if (finder == null || _reading || _done || img.planes.length < 3) return;
    _reading = true;
    final sensor = _controller?.description.sensorOrientation ?? 90;
    try {
      final r = await finder.find(
        YuvFrame(
          Uint8List.fromList(img.planes[0].bytes),
          Uint8List.fromList(img.planes[1].bytes),
          Uint8List.fromList(img.planes[2].bytes),
          img.width,
          img.height,
          img.planes[0].bytesPerRow,
          img.planes[1].bytesPerRow,
          img.planes[1].bytesPerPixel ?? 1,
        ),
        rotation: sensor,
      );
      if (!mounted || _done) return;
      setState(() {
        _agreement.add(r);
        _corners = r == null ? null : [for (final c in r.corners) frameToDisplay(c, img.width, img.height, sensor)];
      });
      if (_agreement.settled) _use();
    } catch (e) {
      if (mounted) setState(() => _error = 'Erreur de lecture : $e');
    } finally {
      _reading = false;
    }
  }

  void _use() {
    final r = _agreement.shown;
    if (r == null || _done) return;
    _done = true;
    Navigator.pop(context, r.letters);
  }

  @override
  Widget build(BuildContext context) {
    final c = _controller;
    final corners = _corners;
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(title: const Text('Lire le chevalet')),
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
                            if (corners != null)
                              CustomPaint(painter: QuadPainter(corners, _agreement.shown?.letters.length == rackSize)),
                          ],
                        ),
                      ),
                    ),
                  ),
                  RackReadingBar(reading: _agreement.shown, onUse: _use),
                ],
              ),
      ),
    );
  }
}

/// What is read so far, and the button that accepts it.
class RackReadingBar extends StatelessWidget {
  const RackReadingBar({super.key, required this.reading, required this.onUse});

  final RackReading? reading;
  final VoidCallback onUse;

  @override
  Widget build(BuildContext context) {
    final r = reading;
    return Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          SizedBox(
            height: 40,
            child: r == null
                ? const Center(
                    child: Text(
                      'Approche-toi et cadre tout le chevalet',
                      style: TextStyle(color: Colors.white),
                    ),
                  )
                : Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      for (var i = 0; i < r.letters.length; i++)
                        Container(
                          width: 36,
                          margin: const EdgeInsets.symmetric(horizontal: 2),
                          alignment: Alignment.center,
                          decoration: BoxDecoration(
                            color: r.probs[i] < _sure ? Colors.orange.shade300 : const Color(0xFFF3E2B3),
                            borderRadius: BorderRadius.circular(4),
                          ),
                          child: Text(
                            r.letters[i],
                            style: const TextStyle(fontSize: 22, fontWeight: FontWeight.bold, color: Colors.black87),
                          ),
                        ),
                    ],
                  ),
          ),
          const SizedBox(height: 12),
          FilledButton.icon(
            onPressed: r == null ? null : onUse,
            icon: const Icon(Icons.check),
            label: Text(r == null ? 'Utiliser ces lettres' : 'Utiliser ces ${r.letters.length} lettre(s)'),
          ),
        ],
      ),
    );
  }
}
