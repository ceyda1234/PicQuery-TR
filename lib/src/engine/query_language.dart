// Query language detection for text search translation routing.
//
// Chinese (CJK ideographs) → zho-eng model, Turkish → tur-eng model, anything
// else is searched as English. Turkish words without Turkish-specific letters
// ("kedi", "deniz") are indistinguishable from English by script alone, so the
// caller may pass [assumeTurkish] (a user setting) to treat Latin-script
// queries as Turkish.

enum QueryLanguage { english, chinese, turkish }

final _chinese = RegExp(r'[一-鿿]');
final _turkishLetters = RegExp(r'[çğıöşüÇĞİÖŞÜ]');
final _latinLetter = RegExp(r'[A-Za-z]');

QueryLanguage detectQueryLanguage(String text, {bool assumeTurkish = false}) {
  if (_chinese.hasMatch(text)) return QueryLanguage.chinese;
  if (_turkishLetters.hasMatch(text)) return QueryLanguage.turkish;
  if (assumeTurkish && _latinLetter.hasMatch(text)) {
    return QueryLanguage.turkish;
  }
  return QueryLanguage.english;
}
