// Which build is installed: Gradle writes the git branch, the commit and the
// date in the Android manifest, and MainActivity reads them back.

import 'package:flutter/services.dart';

const _channel = MethodChannel('scrabbleml/build');

Future<String> buildInfo() async {
  try {
    final info = await _channel.invokeMapMethod<String, String>('info');
    return '${info!['version']} · ${info['source']}\nCompilée le ${info['date']}';
  } on MissingPluginException {
    return 'Inconnue sur cet appareil'; // only Android builds have it
  } catch (e) {
    return 'Inconnue ($e)';
  }
}
