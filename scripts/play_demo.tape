# Record assets/play-demo.gif from an already-processed karaoke directory.
# Prerequisite:
#   .venv/bin/karaoke fixtures/wikipedia-song-45s.mp3 --out ./wikipedia-song-45s-karaoke
# Run:
#   vhs scripts/play_demo.tape

Output assets/play-demo.gif
Require .venv/bin/karaoke

Set Shell "zsh"
Set FontSize 16
Set Width 1000
Set Height 560
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 45ms

Type ".venv/bin/karaoke --play ./wikipedia-song-45s-karaoke"
Enter
Sleep 12s
Type "q"
Sleep 600ms
