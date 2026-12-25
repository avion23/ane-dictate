"""Neural-TTS (Kokoro-82M) distillation corpus: prompts, acoustic conditioning, synthesizers and manifest.

``ane-weights tts-corpus`` synthesizes a 320+ clip multi-voice, multi-speed, acoustically varied 16 kHz PCM WAV
distillation corpus and writes ``manifest.json``. The held-out test prompts are defined here as well, next to the
check that keeps every split disjoint from the training prompts, ``ane_weights.eval.quality`` and
``librispeech_human``; the benchmark built from them is ``ane_weights.eval.closed_loop``.

Kokoro needs the optional ``kokoro-onnx`` package (``pip install kokoro-onnx`` then ``ane-weights tts-corpus``); without
it ``--tts-backend auto`` falls back to piper or macOS ``say`` and says so on stderr.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.signal import fftconvolve, resample_poly

from ane_weights import asr_metrics
from ane_weights.acoustics import make_breath, make_click, trim_edges
from ane_weights.audio import installed_say_voices, pink_noise, read_wav_pcm16, synthesize_say, write_wav_f32
from ane_weights.policy import default_cache_dir
from ane_weights.types import DICTATION_CLAUSES, PAUSE_SENTENCES, RATE

CLI_DESCRIPTION = "Synthesize the multi-voice Neural-TTS (Kokoro-82M) distillation corpus and its manifest.json"
DEFAULT_CACHE_DIR = str(default_cache_dir() / "kokoro_cache")
DEFAULT_TRAIN_DIR = str(default_cache_dir() / "neural_tts_train")
DEFAULT_HUMAN_MANIFEST = str(default_cache_dir() / "librispeech_human/manifest.json")


KOKORO_RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"

KOKORO_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "af_sarah",
    "af_nicole",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
)
VOICE_LANG: dict[str, str] = {v: ("en-gb" if v.startswith("b") else "en-us") for v in KOKORO_VOICES}
SPEED_MIN = 0.88
SPEED_MAX = 1.18
SPEED_LEVELS: tuple[float, ...] = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.13, 1.18)

_SAY_VOICE_FALLBACK: dict[str, tuple[str, ...]] = {
    "af_heart": ("Samantha", "Ava"),
    "af_bella": ("Karen", "Samantha"),
    "af_sarah": ("Tessa", "Samantha"),
    "af_nicole": ("Moira", "Samantha"),
    "am_adam": ("Daniel", "Alex"),
    "am_michael": ("Rishi", "Daniel"),
    "bf_emma": ("Serena", "Kate", "Samantha"),
    "bm_george": ("Daniel", "Oliver"),
}



# ---------------------------------------------------------------------------
# 320 disjoint training prompts across 6 diverse English domains (54x4 + 52x2)
# ---------------------------------------------------------------------------
TRAIN_PROMPTS: tuple[tuple[str, str], ...] = (
    # technical (54)
    ("technical", "Allocating a contiguous ring buffer prevents heap fragmentation during live capture."),
    ("technical", "Verify the half precision activation bounds before exporting the Core ML graph."),
    ("technical", "The scheduler pins background compaction jobs onto efficiency cores overnight."),
    ("technical", "Measure cache miss ratios across aligned matrix tiles before unrolling loops."),
    ("technical", "A lock free queue decouples audio callbacks from neural inference threads."),
    ("technical", "Inspect the stride metadata whenever reshaping multi dimensional feature tensors."),
    ("technical", "Subnormal floating point values degrade throughput on legacy vector pipelines."),
    ("technical", "Preallocating scratch arenas removes jitter from the real time streaming path."),
    ("technical", "Check whether the transducer joint network saturates on loud plosive bursts."),
    ("technical", "Polynomial phase filters suppress forty hertz rumble without smearing consonants."),
    ("technical", "Use monotonic clocks for watchdog deadlines instead of wall calendar timestamps."),
    ("technical", "Batch normalization folding merges affine scale factors into convolution weights."),
    ("technical", "Deterministic replay logs make subtle race conditions trivial to bisect locally."),
    ("technical", "Keep domain invariants explicit inside algebraic enums rather than boolean flags."),
    ("technical", "Profile peak resident memory while compiling large vocabulary beam searches."),
    ("technical", "Signed symmetric quantization avoids zero point subtraction inside dot products."),
    ("technical", "The daemon drains pending socket frames gracefully after receiving terminate signals."),
    ("technical", "Separate pure signal transforms from filesystem adapters to keep tests instantaneous."),
    ("technical", "Verify UTF-8 boundary slicing before truncating long status labels in widgets."),
    ("technical", "Dynamic range compression keeps whispered syllables audible beside studio mics."),
    ("technical", "Check the checksum header on every downloaded binary blob before atomic rename."),
    ("technical", "Symmetric padding preserves phase symmetry across causal depthwise convolutions."),
    ("technical", "Instrument frame drop counters directly inside the capture callback wrapper."),
    ("technical", "Cross entropy distillation aligns student posteriors against frozen teacher logits."),
    ("technical", "Reduce IPC round trips by packing fixed size headers into single writes."),
    ("technical", "Pin thread affinity carefully when benchmarking memory bound matrix multiplications."),
    ("technical", "Avoid hidden global caches that leak state between independent test fixtures."),
    ("technical", "Zero copy memory mapping accelerates cold startup for read only weight archives."),
    ("technical", "Filter out non finite samples at ingress before any downstream DSP runs."),
    ("technical", "Compare polyphase resampling against naive linear interpolation on swept sines."),
    ("technical", "Expose structured JSON metrics so automated regression gates stay reproducible."),
    ("technical", "Check microphone gain staging whenever room noise rises above normal thresholds."),
    ("technical", "Groupwise four bit lookup tables trade small compute overhead for compact storage."),
    ("technical", "Validate schema versions strictly when loading persisted configuration manifests."),
    ("technical", "Keep stack frames shallow inside interrupt handlers and audio render blocks."),
    ("technical", "Run differential fuzzing between the reference decoder and native C++ kernels."),
    ("technical", "Acoustic echo suppressors rely on accurate delay tracking across speaker playback."),
    ("technical", "Monitor thermal throttling during sustained neural engine inference benchmarks."),
    ("technical", "Bound retry backoff exponentially when remote object stores return transient faults."),
    ("technical", "Enforce strict column ordering when serializing Parquet telemetry partitions."),
    ("technical", "Use content addressed hashes to deduplicate identical model checkpoint shards."),
    ("technical", "Calibrate mel filterbank edges carefully against the Nyquist sampling boundary."),
    ("technical", "Flush buffered file descriptors explicitly before reporting checkpoint completion."),
    ("technical", "Keep state machines small so every transition edge can be exhaustively verified."),
    ("technical", "Detect clipped waveform peaks early before computing spectral energy estimates."),
    ("technical", "Track end to end latency from voice endpoint detection to cursor insertion."),
    ("technical", "Compile release targets with link time optimization to inline hot decoder loops."),
    ("technical", "Isolate third party codecs inside sandboxed worker processes with strict quotas."),
    ("technical", "Compare batch decoding accuracy against incremental two hundred millisecond ticks."),
    ("technical", "Record random seeds inside every experiment artifact for exact bit reproduction."),
    ("technical", "Avoid broadcasting mismatched tensor ranks silently inside numerical helpers."),
    ("technical", "Verify endianness explicitly whenever parsing raw binary audio stream headers."),
    ("technical", "Design backpressure rules clearly so slow consumers never exhaust shared queues."),
    ("technical", "Sanitize untrusted file paths before joining them onto temporary work directories."),
    # punctuation (54)
    ("punctuation", "Wait, did Elena already push the updated migration script, or is it pending?"),
    ("punctuation", "First, check the power cable; next, inspect the fuse panel beside the stairs."),
    ("punctuation", "Surprisingly, the older prototype ran cooler—and quieter—than the final revision."),
    ("punctuation", "Hold on! Nobody told me the Tuesday workshop moved to the north auditorium."),
    ("punctuation", "Remember two rules: keep backups offline, and verify restores every single month."),
    ("punctuation", "Rachel's notebook—stained with espresso from yesterday's flight—still held every sketch."),
    ("punctuation", "Well, honestly, I wasn't expecting snow before late November this year."),
    ("punctuation", "Look closely: the shadow falls toward the west, not the southern courtyard."),
    ("punctuation", "Can't we postpone the dry run until Marco's flight lands at dusk?"),
    ("punctuation", "Yes, of course; please leave the signed receipt inside the reception tray."),
    ("punctuation", "Wait—what happened to the spare multimeter we kept inside the top drawer?"),
    ("punctuation", "Hannah brought figs, almonds, and dark rye bread; Liam brought fresh cider."),
    ("punctuation", "That's remarkable! Even the faintest violin harmonics came through crystal clear."),
    ("punctuation", "Note to self: order extra thermal paste, brass standoffs, and braided sleeves."),
    ("punctuation", "Don't forget Sarah's umbrella—dark clouds are rolling over the harbor bridge."),
    ("punctuation", "Excuse me, could you tell me whether this ferry stops at Bainbridge Island?"),
    ("punctuation", "Between you and me, the second draft reads far better than the original."),
    ("punctuation", "Check three details: spelling, unit labels, and trailing whitespace in tables."),
    ("punctuation", "Really? You finished assembling the entire bookshelf in under forty minutes!"),
    ("punctuation", "Although the wind shifted suddenly, the crew held a steady compass heading."),
    ("punctuation", "Wait a second—why does the barometer read lower than yesterday morning?"),
    ("punctuation", "Owen's team won the relay; Maya's quartet took first place in chamber music."),
    ("punctuation", "Sure, let's walk down to the pier—unless you'd rather stay indoors."),
    ("punctuation", "Pack carefully: rain shells, wool socks, dry matches, and a topographic map."),
    ("punctuation", "Wait, isn't that Dr. Morales waving from across the botanical conservatory?"),
    ("punctuation", "No, thank you; black coffee without sugar suits me just fine this morning."),
    ("punctuation", "Surprisingly enough, the antique pendulum clock still keeps time within two seconds."),
    ("punctuation", "Stop! Check the valve alignment before opening the main steam manifold."),
    ("punctuation", "On paper, the plan looked simple; in practice, every seam needed hand fitting."),
    ("punctuation", "Wait—did Mrs. Gallagher mention when the violin recital begins tonight?"),
    ("punctuation", "Let's pause here, review our assumptions, and test the simplest baseline first."),
    ("punctuation", "Look at the sky! Deep violet streaks are spreading behind the ridge."),
    ("punctuation", "David's commentary, while brief, pinpointed the exact flaw in our argument."),
    ("punctuation", "Which route is faster: crossing the suspension bridge or taking the tunnel?"),
    ("punctuation", "Good grief, someone left the greenhouse vents propped open all night long!"),
    ("punctuation", "After dinner, we played chess; later, everyone listened to rain on the roof."),
    ("punctuation", "Wait, shouldn't the backup archive finish verifying before midnight tonight?"),
    ("punctuation", "Carefully—very carefully—lift the glass negative from the chemical bath."),
    ("punctuation", "Three ingredients make the broth shine: charred scallions, ginger, and white miso."),
    ("punctuation", "Honestly, I'd rather debug a deterministic crash than chase a flaky timer."),
    ("punctuation", "Hey! Watch out for the wet paint along the freshly varnished handrail."),
    ("punctuation", "If the battery indicator blinks amber, replace both cells before calibrating."),
    ("punctuation", "Claire's bicycle—painted bright cobalt blue—leaned neatly against the cedar fence."),
    ("punctuation", "Why guess when we can measure the signal directly on the oscilloscope?"),
    ("punctuation", "First came thunder, then a cool gust, and finally heavy summer rain."),
    ("punctuation", "Pardon me, does the museum bookstore remain open until six on Sundays?"),
    ("punctuation", "Not bad at all; in fact, the sourdough crust blistered beautifully this morning."),
    ("punctuation", "Look there: two ospreys are circling steadily above the marsh channel."),
    ("punctuation", "Don't rush the alignment step—precision here saves hours during final assembly."),
    ("punctuation", "Wait, are both microphones muted, or is only the desk channel disabled?"),
    ("punctuation", "Quietly, without waking anyone upstairs, she latched the heavy oak shutters."),
    ("punctuation", "Here's the catch: faster approximations only help if accuracy stays untouched."),
    ("punctuation", "Bravo! That cello solo carried effortlessly to the back of the hall."),
    ("punctuation", "At last, the fog lifted; clear sunlight warmed the terraced hillside vineyards."),
    # numbers (54)
    ("numbers", "The shipment contains 48 ceramic insulators packed inside 6 reinforced crates."),
    ("numbers", "Quarterly cloud spending dropped 18.5% after migrating 34 batch workers."),
    ("numbers", "Book the conference flight for April 14th returning around 6:45 in the evening."),
    ("numbers", "Our lab funded the new spectrometer for $2,450 including calibration certificates."),
    ("numbers", "Between 1994 and 2008, coastal tide gauges recorded steady seasonal shifts."),
    ("numbers", "Mix 250 grams of bread flour with 175 milliliters of lukewarm water."),
    ("numbers", "She placed 3rd overall out of 142 runners during Saturday's trail race."),
    ("numbers", "The ticket subtotal came to $19.75 before adding local transit taxes."),
    ("numbers", "Recordings captured at 48,000 samples per second need anti aliasing filters."),
    ("numbers", "About 76% of surveyed commuters preferred quieter electric regional trains."),
    ("numbers", "In 1978, engineers installed 12 weather stations along the northern glacier."),
    ("numbers", "Each replacement gasket costs $4.25 when ordered in boxes of 20."),
    ("numbers", "Please arrive 15 minutes early for the 10:30 architectural tour on Friday."),
    ("numbers", "The observatory dome rotates 360 degrees smoothly in under 90 seconds."),
    ("numbers", "Membership dues rose from $35 to $42 starting on January 1st."),
    ("numbers", "That vintage lens dates back to 1967 and weighs roughly 610 grams."),
    ("numbers", "Throughput improved by 27.4% while peak power stayed below 18 watts."),
    ("numbers", "Route 9 climbs 1,400 meters over 22 kilometers of winding alpine switchbacks."),
    ("numbers", "We reserved table 17 for 7:15 tonight under the name Alvarez."),
    ("numbers", "Only 2% of incoming frames triggered the fallback silence detector."),
    ("numbers", "The bridge span stretches 1,280 meters across the windswept tidal strait."),
    ("numbers", "Order 14 spools of matte black filament at $23.50 per kilogram."),
    ("numbers", "Since 2016, solar output across the valley grew more than 310%."),
    ("numbers", "The 21st chapter covers thermal expansion between 20 and 85 degrees."),
    ("numbers", "Two round trip rail passes cost exactly $116 at the station kiosk."),
    ("numbers", "Pump pressure held steady at 32.8 pounds per square inch all afternoon."),
    ("numbers", "The 4th prototype shaved 135 milliseconds off median cold boot latency."),
    ("numbers", "Keep freezer storage near minus 18 degrees Celsius for up to 9 months."),
    ("numbers", "Roughly 64% of participants completed all 5 listening sessions without fatigue."),
    ("numbers", "The library catalog indexed 85,000 maps digitized between 1988 and 2021."),
    ("numbers", "Add a $7.50 courier surcharge for deliveries scheduled after 5:30 PM."),
    ("numbers", "Her violin recital starts promptly at 8:00 on May 22nd."),
    ("numbers", "Battery capacity remained at 94.2% after 500 rapid charging cycles."),
    ("numbers", "Platform 11 handles regional departures every 20 minutes until midnight."),
    ("numbers", "The carpentry estimate totals $3,890 for 32 linear feet of shelving."),
    ("numbers", "In 1953, mountaineers established base camp near 5,360 meters elevation."),
    ("numbers", "Test clip 009 measures speech clarity under 16 decibels of fan noise."),
    ("numbers", "Split the $68 dinner bill evenly among the 4 colleagues tonight."),
    ("numbers", "Wind gusts peaked at 54 knots near Buoy 19 shortly past 3:20."),
    ("numbers", "The 12th annual symposium expects 420 researchers from 29 universities."),
    ("numbers", "Subtract 12.5% waste allowance before ordering 900 square feet of tile."),
    ("numbers", "Check serial number 0482 against the warranty ledger from 2019."),
    ("numbers", "A single espresso costs $3.25 at the corner roastery near Fifth Avenue."),
    ("numbers", "Over 89% of packets arrived within 14 milliseconds during peak evening load."),
    ("numbers", "The express train covered 315 kilometers in 2 hours and 10 minutes."),
    ("numbers", "Archive folders older than 90 days compress cleanly at a 6 to 1 ratio."),
    ("numbers", "Our 2nd calibration pass reduced median quantization error by 41.6%."),
    ("numbers", "Reserve 8 gigabytes of unified memory for large model evaluations."),
    ("numbers", "Admission tickets cost $15 for adults and $8 for students on Wednesdays."),
    ("numbers", "In 1982, maritime historians salvaged 40 bronze instruments near the reef."),
    ("numbers", "The kiln held 1,040 degrees Celsius smoothly for 6 consecutive hours."),
    ("numbers", "Track 7 runs 4 minutes and 38 seconds from intro to final fade."),
    ("numbers", "Nearly 99.1% of validation sentences matched the canonical transcript."),
    ("numbers", "The repair invoice lists $245 for parts plus $95 for labor."),
    # commands (54)
    ("commands", "Open the workspace preferences and enable soft wrapping across markdown files."),
    ("commands", "Create a new terminal tab and tail the staging server logs."),
    ("commands", "Select the current paragraph, convert quotes to straight ASCII, and save."),
    ("commands", "Mute desktop notifications for two hours while recording voice notes."),
    ("commands", "Switch the audio input device back to the USB condenser microphone."),
    ("commands", "Search the repository for deprecated environment flags and list every match."),
    ("commands", "Export this spreadsheet as comma separated values into the reports folder."),
    ("commands", "Increase editor font size by two points and hide the minimap."),
    ("commands", "Start a twenty five minute focus timer labeled architecture draft."),
    ("commands", "Move all screenshots from last week into the archived design directory."),
    ("commands", "Run the fast unit test suite and pause if any assertion fails."),
    ("commands", "Reply to Jordan saying the updated benchmark report is ready for review."),
    ("commands", "Split the editor pane vertically and open the header file alongside."),
    ("commands", "Clear stale build caches outside the repository before measuring disk usage."),
    ("commands", "Set the screen brightness to seventy percent and enable night shift."),
    ("commands", "Jump to line four hundred twelve and inspect the buffer length guard."),
    ("commands", "Add a reminder for tomorrow morning to renew the studio lease."),
    ("commands", "Compare the two JSON summaries and print every field that changed."),
    ("commands", "Pause music playback whenever the dictation hotkey becomes active."),
    ("commands", "Trim trailing silence from the selected audio clip beyond half a second."),
    ("commands", "Bookmark this documentation section under local speech synthesis notes."),
    ("commands", "Format all modified Python files using the project style configuration."),
    ("commands", "Toggle high contrast borders on floating status windows for visibility."),
    ("commands", "Schedule an automated backup check every Sunday evening at eight."),
    ("commands", "Close unused browser tabs except the two reference documentation pages."),
    ("commands", "Rename the exported wave file using today's year month day prefix."),
    ("commands", "Copy the diagnostic summary to the clipboard without trailing line breaks."),
    ("commands", "Check available disk space on the external solid state drive."),
    ("commands", "Open the calendar view for next Monday and block two hours for reading."),
    ("commands", "Pin the terminal window to the bottom third of the primary display."),
    ("commands", "Verify that every audio clip uses sixteen kilohertz mono sampling."),
    ("commands", "Collapse all folded code blocks except the active test module."),
    ("commands", "Send the meeting agenda link to the acoustics working group channel."),
    ("commands", "Reload the user configuration file without restarting the background daemon."),
    ("commands", "Highlight every sentence exceeding twenty five words in the draft essay."),
    ("commands", "Create a clean temporary directory and extract the compressed log bundle."),
    ("commands", "Switch keyboard layout back to United States English immediately."),
    ("commands", "Check battery health percentage and current adapter wattage."),
    ("commands", "Sort the manifest entries alphabetically by clip identifier."),
    ("commands", "Play back the last recorded utterance at normal speed."),
    ("commands", "Lock the workstation display before stepping away from the desk."),
    ("commands", "Filter the crash log output for warnings emitted after noon."),
    ("commands", "Reset zoom level across all open image inspection windows."),
    ("commands", "Print the SHA-256 digest of the downloaded neural voice weights."),
    ("commands", "Archive completed sprint tasks and move blockers to the top."),
    ("commands", "Open the microphone privacy panel inside system settings."),
    ("commands", "List every active background listener bound to local Unix sockets."),
    ("commands", "Duplicate the baseline config file and adjust the silence threshold."),
    ("commands", "Undo the last text insertion and restore the previous cursor position."),
    ("commands", "Measure idle power draw for thirty seconds with the display dimmed."),
    ("commands", "Append the new benchmark row to the weekly tracking table."),
    ("commands", "Disable automatic capitalization inside code comment blocks."),
    ("commands", "Verify network reachability to the local build cache mirror."),
    ("commands", "Clean up temporary intermediate files once verification completes."),
    # dialogue (52)
    ("dialogue", "Could you speak a little closer to the desk mic when reading numbers?"),
    ("dialogue", "I thought the rain would clear by noon, yet the valley stays misty."),
    ("dialogue", "Whenever you're ready, read the confirmation phrase at your natural pace."),
    ("dialogue", "Let's grab tea around four and go over the acoustics notes together."),
    ("dialogue", "Did you notice how much crisper the snare sounds after moving the baffle?"),
    ("dialogue", "Sorry I missed your call earlier; I was cycling home through heavy wind."),
    ("dialogue", "Tell Marcus we found the missing adapter tucked inside the camera case."),
    ("dialogue", "Honestly, the smaller model handles rapid conversational turns surprisingly well."),
    ("dialogue", "Would you mind repeating that street address once more for my notes?"),
    ("dialogue", "We should leave before five if we want seats near the stage."),
    ("dialogue", "Please let me know whether Tuesday morning or Thursday afternoon works better."),
    ("dialogue", "It took three tries, though the espresso dial finally hit the sweet spot."),
    ("dialogue", "Have you checked whether the greenhouse heater turned on before frost?"),
    ("dialogue", "Sure thing, I'll drop the parcel at the post office after lunch."),
    ("dialogue", "Even with traffic across the bridge, we arrived with ten minutes to spare."),
    ("dialogue", "Remind me why we switched from ceramic capacitors to film capacitors here."),
    ("dialogue", "That bakery around the corner bakes cardamom knots only on Saturdays."),
    ("dialogue", "I'd love to hear how the field recordings turned out in the canyon."),
    ("dialogue", "Wait until you see the tide pools at low water tomorrow morning."),
    ("dialogue", "Thanks for catching that off by one bug before we tagged the release."),
    ("dialogue", "Do you prefer sparkling water or still water with your lunch?"),
    ("dialogue", "Believe it or not, the wooden canoe still glides effortlessly after repairs."),
    ("dialogue", "Whenever someone clears their throat nearby, the noise gate shouldn't trigger."),
    ("dialogue", "Let's check the ferry schedule first so we don't wait at the dock."),
    ("dialogue", "Can you hear the refrigerator hum creeping into the background recording?"),
    ("dialogue", "My neighbor lends me fresh rosemary whenever I make roasted potatoes."),
    ("dialogue", "Take your time reading the paragraph; accuracy matters more than speed."),
    ("dialogue", "I left the spare house keys inside the ceramic bowl beside the door."),
    ("dialogue", "Should we order extra oat milk before the weekend workshop begins?"),
    ("dialogue", "That explanation finally made sense once you sketched the state diagram."),
    ("dialogue", "Drop me a quick note once your train pulls into central station."),
    ("dialogue", "Nothing beats walking along the boardwalk right after an autumn storm."),
    ("dialogue", "Ask Priya if she still needs the condenser microphone for Monday's interview."),
    ("dialogue", "We barely noticed the fan noise once the acoustic panels went up."),
    ("dialogue", "Feel free to pause mid sentence whenever you need to check a figure."),
    ("dialogue", "I forgot to pack sunglasses, though the overcast sky made driving easy."),
    ("dialogue", "How long does the ferry crossing usually take in calm weather?"),
    ("dialogue", "Let's test one quiet utterance and one loud utterance back to back."),
    ("dialogue", "Send over the updated slides whenever you finish polishing the charts."),
    ("dialogue", "I didn't realize how fast the neural synthesizer runs on laptop hardware."),
    ("dialogue", "Could someone dim the overhead lights while we inspect the projection?"),
    ("dialogue", "We cooked pasta with roasted cherry tomatoes, garlic, and fresh thyme."),
    ("dialogue", "Check if the hallway door is latched so street noise stays outside."),
    ("dialogue", "You're right—testing on varied synthetic voices exposes blind spots quickly."),
    ("dialogue", "Let me grab a notepad before you list the remaining action items."),
    ("dialogue", "Did the package arrive dry despite the sudden downpour this afternoon?"),
    ("dialogue", "Please keep the window cracked just enough for fresh air circulation."),
    ("dialogue", "I haven't visited that botanical garden since the conservatory reopened."),
    ("dialogue", "Why don't we compare both recordings side by side with headphones on?"),
    ("dialogue", "That's the clearest explanation of quantization noise I've heard all week."),
    ("dialogue", "Tell me if the playback volume sounds balanced across both earpieces."),
    ("dialogue", "We'll celebrate once every single integration check turns green."),
    # prose (52)
    (
        "prose",
        "Early morning mist lingered over the terraced rice paddies while swallows darted between bamboo groves.",
    ),
    ("prose", "Craftsmen planed seasoned walnut boards slowly until curls of fragrant wood covered the shop floor."),
    ("prose", "Along the basalt headland, waves dissolved into white foam before retreating across dark pebbles."),
    (
        "prose",
        "Historians traced the maritime trade route through hundreds of inked entries in fragile customs ledgers.",
    ),
    ("prose", "As twilight settled across the orchard, crickets began their steady chorus beneath the apple branches."),
    ("prose", "Careful observation often reveals simple mechanical flaws hidden inside seemingly complex systems."),
    ("prose", "Winter sunlight slanted through tall workshop windows, illuminating dust motes above the brass lathe."),
    ("prose", "Geographers compared aerial photographs taken decades apart to measure shifts along the braided river."),
    ("prose", "Freshly roasted chestnuts warmed cold fingers while streetcars rattled past the brick corner market."),
    ("prose", "Botanical illustrators capture subtle leaf venation that casual snapshots frequently flatten out."),
    (
        "prose",
        "Beyond the timberline, hardy cushion plants anchor themselves against fierce winds inside granite crevices.",
    ),
    ("prose", "Orchestral acoustics depend as much on wooden wall geometry as on the musicians themselves."),
    ("prose", "After days of steady drizzle, clear skies revealed fresh snow dusting every distant summit."),
    ("prose", "Restoring stone dry walls requires patience to match irregular boulders without relying on mortar."),
    ("prose", "Migrating geese formed shifting ribbons overhead as autumn dusk cooled the shallow estuary."),
    ("prose", "Clean architectural drawings convey spatial proportion clearly without requiring ornate shading."),
    (
        "prose",
        "Inside the quiet planetarium, starfields rotated overhead while the narrator explained seasonal "
        "constellations.",
    ),
    ("prose", "Salt spray coated the lighthouse glass each winter, demanding weekly polishing from the keepers."),
    ("prose", "Good typography guides the reader smoothly across long paragraphs without calling attention to itself."),
    ("prose", "Streams fed by late snowmelt murmured softly beneath mossy logs in the shaded ravine."),
    ("prose", "Glassblowers gather molten amber cleanly from the furnace before shaping delicate ribbed vessels."),
    ("prose", "Field linguists preserve spoken cadence carefully so regional idioms survive across generations."),
    ("prose", "Old stone bridges endure centuries of spring floods because arches channel weight into solid bedrock."),
    ("prose", "Market stalls overflowed with blood oranges, fennel bulbs, and bundles of crisp purple radishes."),
    ("prose", "Even modest improvements in signal clarity compound dramatically across long listening sessions."),
    ("prose", "Night ferries traced silver wakes across dark harbor water beneath blinking channel buoys."),
    ("prose", "Watchmakers balance tiny hairsprings under bright loupes until each oscillation ticks evenly."),
    ("prose", "Tucked behind the iron foundry, a small courtyard garden flourished in warm microclimate shelter."),
    ("prose", "Clear scientific prose states assumptions plainly so readers can verify every step independently."),
    ("prose", "Heavy wool blankets and cedar chests kept winter dampness out of the mountain cabin."),
    ("prose", "Surveyors carried brass levels across steep meadows to chart reliable irrigation contours."),
    ("prose", "Wild blackberries ripened along sunlit hedgerows beside narrow gravel farm lanes."),
    ("prose", "Acoustic designers balance absorption and diffusion carefully so speech remains natural and warm."),
    ("prose", "Early printing houses cast durable lead type from hand engraved steel punches."),
    ("prose", "Calm bay waters mirrored tall spruce silhouettes long before the morning breeze stirred."),
    ("prose", "Fermentation rewards clean vessels, steady temperatures, and unhurried patience over shortcuts."),
    ("prose", "Red clay roof tiles glowed softly under late afternoon sun across the hillside village."),
    ("prose", "Cartographers shaded underwater contours carefully to guide fishing boats past hidden shoals."),
    ("prose", "Gentle rain drummed steadily against corrugated tin roofs throughout the sleepy afternoon."),
    ("prose", "Practicing scales slowly builds muscle memory that holds steady under concert hall pressure."),
    ("prose", "Dense pine needles carpeted the narrow ridge trail, muffling footsteps in quiet woods."),
    ("prose", "Ceramic glazes shift unexpectedly from pale celadon to deep iron brown inside wood kilns."),
    ("prose", "Balanced diets of open datasets and realistic acoustics prevent brittle overfitting in speech models."),
    ("prose", "Lanterns bobbed along the stone pier as crew members coiled damp hemp mooring lines."),
    ("prose", "Subtle prosody cues signal whether a speaker intends a tentative aside or a firm conclusion."),
    ("prose", "Copper gutters weathered gracefully from bright metallic sheen to muted sea green patina."),
    ("prose", "Quiet neighborhood libraries remain welcoming spaces for unhurried reading and local study."),
    ("prose", "Spring tides expose rocky ledges teeming with purple sea stars and clinging limpets."),
    ("prose", "Thoughtful engineering favors simple verifiable designs over clever abstractions that hide costs."),
    ("prose", "Harvest lanterns illuminated rows of drying persimmons beneath curved wooden eaves."),
    ("prose", "Steady breaths and relaxed pacing help dictation engines capture long technical explanations cleanly."),
    ("prose", "Far out beyond the breakwater, cargo vessels waited calmly for the morning harbor pilot."),
)


# ---------------------------------------------------------------------------
# 64-clip held-out test bank (58 unique speech prompts + 6 non-speech clips)
# Completely disjoint from TRAIN_PROMPTS, eval/quality.py, bench/latency.py,
# gptq.py and librispeech_human.
# ---------------------------------------------------------------------------
TECHNICAL_TEST_PROMPTS: tuple[str, ...] = (
    "Inspect the quantization scale vector before exporting the compiled neural graph.",
    "Ring buffers eliminate heap allocations inside real time microphone capture callbacks.",
    "Verify that every floating point input passes finiteness checks at module ingress.",
    "Linear phase polyphase resampling prevents aliasing when converting twenty four kilohertz audio.",
    "Keep core business transitions pure while pushing socket and file I/O to edges.",
    "The streaming transducer decoder holds partial tokens briefly until silence confirms stability.",
    "Profile neural engine duty cycle separately from host CPU preprocessing overhead.",
    "Check branch prediction and cache locality across inner convolution accumulation loops.",
    "Use explicit finite state machines instead of tangled boolean flags for session lifecycles.",
    "Weighted calibration covariance captures channel sensitivity much better than uniform rounding.",
    "Enforce strict manifest checksums before trusting cached weights on local storage.",
    "Separate raw acoustic metrics from canonical inverse text normalization word error scoring.",
    "Symmetric eight bit row scaling preserves small signal slopes without biasing zero.",
    "Deterministic pseudo random generators keep acoustic noise sweeps repeatable across machines.",
    "Bounded single producer queues protect the audio thread against slow disk writers.",
    "Differential testing compares optimized assembly outputs against double precision mathematical references.",
)

NUMBERS_TEST_PROMPTS: tuple[str, ...] = (
    "The quarterly audit covered $4,250 in studio microphones across 18 regional desks.",
    "Flight 612 departs on November 9th at 8:45 AM from terminal 3.",
    "Model size shrank 62.5% after applying 4 bit lookup quantization.",
    "From 1987 to 2004, coastal observatories logged 1,640 clear viewing nights.",
    "Each insulated copper reel sells for $28.75 when purchased in sets of 5.",
    "Our 2nd benchmark batch finished in 14.8 seconds across 64 held out utterances.",
    "Keep refrigerator storage near 4 degrees Celsius and humidity under 45%.",
    "The 31st annual acoustics conference drew 580 engineers to Boston in 2023.",
    "Reserve 12 seats for 7:30 PM on December 14th under the name Takahashi.",
    "Peak signal energy reached minus 16 decibels while room rumble stayed at minus 48.",
    "Two replacement power supplies cost $139 including expedited 2 day courier shipping.",
    "Between 1964 and 1979, transit ridership climbed 38% across 14 downtown routes.",
    "Test case 019 verifies exact rational decimation from 24,000 down to 16,000 hertz.",
    "The contractor quoted $960 for rewiring 24 shielded audio jacks.",
)

PAUSE_TEST_PROMPTS: tuple[tuple[str, ...], ...] = (
    (
        "When I dictate technical notes slowly",
        "the recognizer should wait patiently across short breaths",
        "instead of splitting one clean thought into fragments.",
    ),
    (
        "Yesterday we inspected the microphone stand",
        "tightened the shock mount knob",
        "and checked levels across three rooms.",
    ),
    (
        "Before committing any refactor",
        "run the full regression suite locally",
        "and inspect every line of the diff.",
    ),
    (
        "During quiet afternoon rehearsals",
        "even soft footsteps along the wooden hallway",
        "can confuse poorly tuned voice activity detectors.",
    ),
    (
        "If the background fan spins up",
        "keep speaking at a steady conversational volume",
        "until the dictation window finishes recording.",
    ),
    (
        "After reviewing the spectrogram plots",
        "we noticed minor aliasing near eight kilohertz",
        "and tightened the anti aliasing filter cutoff.",
    ),
    (
        "Please gather the spare XLR cables",
        "label every channel neatly with masking tape",
        "and store them inside the flight case.",
    ),
    (
        "Even when someone pauses briefly to think",
        "the cursor should never jump backward",
        "or insert unexpected capital letters mid phrase.",
    ),
    (
        "Check the sample rate metadata first",
        "confirm sixteen bit mono formatting",
        "and skip any clip with missing headers.",
    ),
    (
        "Outside the workshop window",
        "heavy autumn rain tapped steadily on slate tiles",
        "while the furnace hummed softly downstairs.",
    ),
    (
        "Take a calm breath between clauses",
        "keep phrases clear and natural",
        "and let the streaming decoder settle cleanly.",
    ),
    (
        "First measure the dry baseline transcript",
        "then add controlled room reverberation",
        "and verify how much normalized error changes.",
    ),
    (
        "Once the new weights finish exporting",
        "copy the manifest outside the git tree",
        "and archive the raw evaluation JSON report.",
    ),
    (
        "Good evaluation suites never reuse training sentences",
        "because honest generalization requires unseen prompts",
        "spoken by diverse voices under realistic conditions.",
    ),
)

NOISY_REVERB_TEST_PROMPTS: tuple[str, ...] = (
    "Calibration drift often hides behind optimistic averages on clean studio sentences.",
    "Could you pull the thermal camera log from station seven before noon?",
    "Reverberant conference rooms smear consonant transitions across several audio frames.",
    "Please confirm whether the backup battery holds charge past forty five minutes.",
    "Distant street traffic blends with air conditioning rumble below two hundred hertz.",
    "Never let silent padding distort active speech signal to noise estimates.",
    "The brass barometer needle dipped sharply ahead of the coastal squall.",
    "Check every cable shield carefully whenever sixty hertz hum appears in captures.",
    "Acoustic reflections inside tiled kitchens challenge short window speech detectors.",
    "Read the serial identifier aloud slowly while standing three feet away.",
    "Ventilation ducts carry steady low frequency noise throughout older brick buildings.",
    "Even moderate room echo doubles apparent syllable overlap during fast speech.",
    "Remember to measure active frame energy rather than averaging long trailing silences.",
    "Strong noise robustness keeps voice commands reliable outside quiet recording booths.",
)


# ---------------------------------------------------------------------------
# Pure audio DSP, resampling, and acoustic transforms
# ---------------------------------------------------------------------------
def resample_to_16k(samples: np.ndarray, src_sr: int) -> np.ndarray:
    """Resamples 1D finite audio from ``src_sr`` Hz to 16 kHz via polyphase FIR anti-aliasing."""
    if src_sr <= 0:
        raise ValueError(f"sample rate must be positive, got {src_sr}")
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"expected 1D mono audio, got shape {x.shape}")
    if x.size == 0:
        return x.copy()
    if not np.isfinite(x).all():
        raise ValueError("audio contains non-finite samples")
    if src_sr == RATE:
        return x.copy()
    g = math.gcd(RATE, src_sr)
    up, down = RATE // g, src_sr // g
    y = resample_poly(x.astype(np.float64), up, down)
    return y.astype(np.float32)






def measure_active_rms(x: np.ndarray, sr: int = RATE) -> float:
    """Measures active speech RMS across 20 ms frames so leading/trailing silence does not skew SNR."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("active RMS requires a non-empty 1D array")
    if not np.isfinite(arr).all():
        raise ValueError("audio contains non-finite samples")
    frame = max(int(0.02 * sr), 1)
    n_frames = arr.size // frame
    if n_frames == 0:
        return float(np.sqrt(np.mean(arr**2)))
    frames = arr[: n_frames * frame].reshape(n_frames, frame)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 1e-12:
        return 0.0
    active = frame_rms >= max(1e-4, 0.05 * peak_rms)
    if not np.any(active):
        return float(np.sqrt(np.mean(arr**2)))
    return float(np.sqrt(np.mean(frames[active] ** 2)))


def scale_to_active_rms(x: np.ndarray, target_rms: float = 0.125, peak_limit: float = 0.85) -> np.ndarray:
    """Normalizes speech level to ``target_rms`` (about -18 dBFS) while avoiding clipping headroom issues."""
    arr = np.asarray(x, dtype=np.float32)
    rms = measure_active_rms(arr)
    if rms <= 1e-9:
        raise ValueError("cannot normalize zero-energy audio")
    y = arr * (target_rms / rms)
    peak = float(np.max(np.abs(y)))
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return y.astype(np.float32)


def apply_snr_noise(
    rng: np.random.Generator,
    x: np.ndarray,
    snr_db: float,
    *,
    hum_hz: float = 60.0,
    hum_weight: float = 0.15,
    dc_offset: float = 0.0,
) -> np.ndarray:
    """Adds unit-normalized pink/HVAC noise + 60 Hz hum at exact active-speech ``snr_db`` plus optional DC."""
    arr = np.asarray(x, dtype=np.float32)
    sig_rms = measure_active_rms(arr)
    if sig_rms <= 1e-9:
        raise ValueError("cannot add SNR-calibrated noise to silent signal")
    if not 0.0 <= hum_weight <= 1.0:
        raise ValueError(f"hum_weight must lie in [0, 1], got {hum_weight}")
    t = np.arange(len(arr), dtype=np.float64) / RATE
    noise = (1.0 - hum_weight) * pink_noise(rng, len(arr)).astype(np.float64) + hum_weight * np.sin(
        2.0 * math.pi * hum_hz * t
    )
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    if noise_rms <= 1e-12:
        raise RuntimeError("generated noise has zero RMS")
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    y = arr.astype(np.float64) + noise * (target_noise_rms / noise_rms) + dc_offset
    return np.clip(y, -0.98, 0.98).astype(np.float32)


def apply_room_reverb(rng: np.random.Generator, x: np.ndarray, rt60_s: float = 0.42) -> np.ndarray:
    """Convolves speech with a synthetic early-reflection + exponential-tail RIR with given ``rt60_s``."""
    if not 0.05 <= rt60_s <= 2.0:
        raise ValueError(f"rt60_s out of supported range [0.05, 2.0]: {rt60_s}")
    arr = np.asarray(x, dtype=np.float32)
    in_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if in_rms <= 1e-9:
        raise ValueError("cannot apply reverb to zero-energy audio")
    n_ir = max(int(round(rt60_s * RATE)), 1)
    t = np.arange(n_ir, dtype=np.float64) / RATE
    ir = np.zeros(n_ir, dtype=np.float64)
    ir[0] = 1.0
    for delay_ms, amp in ((11, 0.35), (23, 0.24), (37, 0.16), (53, 0.11)):
        idx = int(delay_ms * RATE / 1000)
        if idx < n_ir:
            ir[idx] += amp
    decay = np.exp(-math.log(1000.0) * t / rt60_s)
    tail_idx = int(0.02 * RATE)
    if tail_idx < n_ir:
        ir[tail_idx:] += 0.14 * rng.standard_normal(n_ir - tail_idx) * decay[tail_idx:]
    y = fftconvolve(arr.astype(np.float64), ir, mode="full")[: len(arr)]
    out_rms = float(np.sqrt(np.mean(y**2)))
    if out_rms > 1e-12:
        y *= in_rms / out_rms
    return np.clip(y, -0.98, 0.98).astype(np.float32)








def add_tail_silence_and_breath(
    rng: np.random.Generator,
    x: np.ndarray,
    *,
    lead_s: float = 0.28,
    tail_s: float = 0.75,
    breath_rms: float = 0.028,
    include_click: bool = False,
) -> np.ndarray:
    """Wraps speech in realistic quiet room floor plus a trailing breath/click perturbation."""
    lead = 0.002 * pink_noise(rng, int(round(lead_s * RATE)))
    tail_n = max(int(round(tail_s * RATE)), int(0.35 * RATE))
    tail = 0.0025 * pink_noise(rng, tail_n)
    breath = make_breath(rng, dur_s=0.22, rms=breath_rms)
    at = min(int(0.14 * RATE), max(tail_n - len(breath), 0))
    if at + len(breath) <= tail_n:
        tail[at : at + len(breath)] += breath
    if include_click and tail_n > int(0.45 * RATE):
        clk = make_click(rng, dur_s=0.014, peak=0.045)
        c_at = int(0.42 * RATE)
        if c_at + len(clk) <= tail_n:
            tail[c_at : c_at + len(clk)] += clk
    return np.clip(np.concatenate([lead, x, tail]), -0.98, 0.98).astype(np.float32)


def pad_room_floor(rng: np.random.Generator, x: np.ndarray, lead_s: float = 0.30, tail_s: float = 0.35) -> np.ndarray:
    """Pads audio with low-level (-54 dBFS) room noise matching realistic mic capture edges."""
    lead = 0.002 * pink_noise(rng, int(round(lead_s * RATE)))
    tail = 0.002 * pink_noise(rng, int(round(tail_s * RATE)))
    return np.clip(np.concatenate([lead, x, tail]), -0.98, 0.98).astype(np.float32)


# ---------------------------------------------------------------------------
# TTS text conditioning & Kokoro / Piper / Say synthesis adapters
# ---------------------------------------------------------------------------
def prepare_tts_text(text: str) -> str:
    """Rewrites what the espeak front end of Kokoro reads differently from the reference a person would speak.

    The spoken words must be the ones ``asr_metrics.normalize_asr_words`` derives from the reference, or a
    correct transcript is scored as an error: ``$42.50`` is read "dollar 42.50", ``I/O`` "I slash O" and
    ``019`` "zero nineteen", so they are synthesized as ``42 dollars 50 cents``, ``I O`` and ``0 1 9``.
    """

    def _is_word_ch(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    def _expand_dollar_amounts(src: str) -> str:
        out: list[str] = []
        i, n = 0, len(src)
        while i < n:
            if src[i] == "$" and i + 1 < n and src[i + 1].isascii() and src[i + 1].isdigit():
                j = i + 1
                while j < n and src[j].isascii() and src[j].isdigit():
                    j += 1
                while j + 4 <= n and src[j] == "," and src[j + 1 : j + 4].isascii() and src[j + 1 : j + 4].isdigit():
                    j += 4
                whole = src[i + 1 : j]
                frac = ""
                end = j
                if j + 1 < n and src[j] == "." and src[j + 1].isascii() and src[j + 1].isdigit():
                    k = j + 1
                    while k < n and src[k].isascii() and src[k].isdigit():
                        k += 1
                    frac = src[j + 1 : k]
                    end = k
                if end == n or not _is_word_ch(src[end]):
                    val = int(whole.replace(",", ""))
                    if not frac:
                        out.append(f"{whole} {'dollar' if val == 1 else 'dollars'}")
                    elif len(frac) == 2:
                        unit = "dollar" if val == 1 else "dollars"
                        cents = int(frac)
                        if cents == 0:
                            out.append(f"{whole} {unit}")
                        else:
                            out.append(f"{whole} {unit} {cents} {'cent' if cents == 1 else 'cents'}")
                    else:
                        out.append(f"{whole}.{frac} dollars")
                    i = end
                    continue
            out.append(src[i])
            i += 1
        return "".join(out)

    def _expand_zero_codes(src: str) -> str:
        out: list[str] = []
        i, n = 0, len(src)
        while i < n:
            if (
                src[i] == "0"
                and (i == 0 or not (_is_word_ch(src[i - 1]) or src[i - 1] in ".,:$"))
                and i + 1 < n
                and src[i + 1].isascii()
                and src[i + 1].isdigit()
            ):
                j = i + 1
                while j < n and src[j].isascii() and src[j].isdigit():
                    j += 1
                bad_after = j < n and (
                    _is_word_ch(src[j])
                    or (src[j] in ".,:" and j + 1 < n and src[j + 1].isascii() and src[j + 1].isdigit())
                )
                if not bad_after:
                    out.append(" ".join(src[i:j]))
                    i = j
                    continue
            out.append(src[i])
            i += 1
        return "".join(out)

    def _space_letter_slashes(src: str) -> str:
        out = list(src)
        for i in range(1, len(out) - 1):
            if (
                out[i] == "/"
                and out[i - 1].isascii()
                and out[i - 1].isalpha()
                and out[i + 1].isascii()
                and out[i + 1].isalpha()
            ):
                out[i] = " "
        return "".join(out)

    t = _expand_dollar_amounts(asr_metrics.spoken_currency_scale(text))
    t = _expand_zero_codes(t)
    return _space_letter_slashes(t)


class Synthesizer(Protocol):
    backend_name: str

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[np.ndarray, str]:
        """Synthesizes ``text`` at ``speed`` and returns ``(mono_16k_f32, actual_voice_id)``."""


@dataclass
class KokoroSynthesizer:
    """Kokoro-82M neural TTS synthesizer backed by ``kokoro-onnx``."""

    kokoro: Any
    available_voices: set[str]
    backend_name: str = "kokoro-82m"

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[np.ndarray, str]:
        if voice not in self.available_voices:
            raise ValueError(f"Kokoro voice {voice!r} not found in voices bundle")
        lang = VOICE_LANG.get(voice, "en-gb" if voice.startswith("b") else "en-us")
        spoken = prepare_tts_text(text)
        audio, src_sr = self.kokoro.create(spoken, voice=voice, speed=float(speed), lang=lang)
        return resample_to_16k(np.asarray(audio, dtype=np.float32), int(src_sr)), voice


@dataclass
class PiperSynthesizer:
    """Offline fallback synthesizer using ``piper`` CLI if installed with an explicit voice model."""

    piper_bin: str
    model_path: pathlib.Path
    backend_name: str = "piper-tts"

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[np.ndarray, str]:
        spoken = prepare_tts_text(text)
        length_scale = 1.0 / max(speed, 0.5)
        with tempfile.TemporaryDirectory() as tmp:
            wav_p = pathlib.Path(tmp) / "piper.wav"
            subprocess.run(
                [
                    self.piper_bin,
                    "--model",
                    str(self.model_path),
                    "--length_scale",
                    f"{length_scale:.3f}",
                    "--output_file",
                    str(wav_p),
                ],
                input=spoken,
                text=True,
                check=True,
                capture_output=True,
            )
            samples, sr = read_wav_pcm16(wav_p)
        return resample_to_16k(samples, sr), f"piper:{self.model_path.stem}"


@dataclass
class SaySynthesizer:
    """Offline fallback synthesizer using macOS ``/usr/bin/say``."""

    installed_voices: set[str]
    backend_name: str = "macos-say"

    def _pick_voice(self, kokoro_voice: str) -> str:
        for cand in _SAY_VOICE_FALLBACK.get(kokoro_voice, ("Samantha", "Daniel")):
            if cand in self.installed_voices:
                return cand
        return sorted(self.installed_voices)[0] if self.installed_voices else "Samantha"

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[np.ndarray, str]:
        say_voice = self._pick_voice(voice)
        rate_wpm = int(round(175.0 * speed))
        spoken = prepare_tts_text(text)
        with tempfile.TemporaryDirectory() as tmp:
            samples = synthesize_say(spoken, pathlib.Path(tmp) / "say.wav", voice=say_voice, rate_wpm=rate_wpm)
        return samples, f"say:{say_voice}"


def _download_file_atomic(url: str, dst: pathlib.Path, timeout_s: float = 120.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp, open(tmp, "wb") as out:
            if getattr(resp, "status", 200) >= 400:
                raise RuntimeError(f"HTTP {resp.status} downloading {url}")
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"downloaded empty file from {url}")
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def ensure_kokoro_assets(cache_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Ensures ``kokoro-v1.0.onnx`` and ``voices-v1.0.bin`` exist in ``cache_dir``, downloading if absent."""
    model_path = cache_dir / KOKORO_MODEL_FILENAME
    voices_path = cache_dir / KOKORO_VOICES_FILENAME
    for fname, path in ((KOKORO_MODEL_FILENAME, model_path), (KOKORO_VOICES_FILENAME, voices_path)):
        if path.is_file() and path.stat().st_size > 0:
            continue
        url = f"{KOKORO_RELEASE_BASE}/{fname}"
        print(f"Downloading {fname} into {cache_dir} ...", file=sys.stderr, flush=True)
        _download_file_atomic(url, path)
    return model_path, voices_path


def build_synthesizer(
    backend: str,
    cache_dir: pathlib.Path,
    *,
    piper_model: pathlib.Path | None = None,
) -> Synthesizer:
    """Selects Kokoro-82M by default, falling back cleanly to ``piper-tts`` or ``say`` if offline/unavailable."""
    if backend in ("auto", "kokoro"):
        try:
            from kokoro_onnx import Kokoro

            model_path, voices_path = ensure_kokoro_assets(cache_dir)
            kokoro = Kokoro(str(model_path), str(voices_path))
            return KokoroSynthesizer(kokoro=kokoro, available_voices=set(kokoro.get_voices()))
        except (ImportError, OSError, urllib.error.URLError, RuntimeError, ValueError) as exc:
            if backend == "kokoro":
                raise RuntimeError(f"Kokoro-82M initialization failed: {exc}") from exc
            print(f"Warning: Kokoro-82M unavailable ({exc}); falling back to offline TTS.", file=sys.stderr)

    if backend in ("auto", "piper"):
        piper_bin = shutil.which("piper")
        if piper_bin and piper_model and piper_model.is_file():
            return PiperSynthesizer(piper_bin=piper_bin, model_path=piper_model)
        if backend == "piper":
            raise RuntimeError("piper-tts requested, but `piper` binary or --piper-model is unavailable")

    if backend in ("auto", "say"):
        if pathlib.Path("/usr/bin/say").is_file():
            return SaySynthesizer(installed_voices=installed_say_voices())
        if backend == "say":
            raise RuntimeError("macOS `/usr/bin/say` is not available")

    raise RuntimeError(f"No usable TTS synthesizer available for backend={backend!r}")


# ---------------------------------------------------------------------------
# Prompt disjointness checks & deterministic corpus/benchmark construction
# ---------------------------------------------------------------------------
def _eval_quality_texts() -> list[str]:
    """Speech prompts of ``ane_weights.eval.quality``, for strict disjointness checking."""
    texts = [t for _, t in DICTATION_CLAUSES]
    for _, clauses, full_ref in PAUSE_SENTENCES:
        texts.append(full_ref)
        texts.extend(clauses)
    return texts


def collect_disjointness_violations(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    eval_quality_texts: Sequence[str],
    human_texts: Sequence[str],
) -> list[str]:
    """Returns human-readable violation strings if any prompt overlaps across splits."""
    errors: list[str] = []
    train_norm = {tuple(asr_metrics.normalize_asr_words(t)): t for t in train_texts}
    test_norm = {tuple(asr_metrics.normalize_asr_words(t)): t for t in test_texts}
    eq_norm = {tuple(asr_metrics.normalize_asr_words(t)): t for t in eval_quality_texts}
    hum_norm = {tuple(asr_metrics.normalize_asr_words(t)): t for t in human_texts}

    for k in set(train_norm) & set(test_norm):
        errors.append(f"train/test overlap: {train_norm[k]!r} vs {test_norm[k]!r}")
    for k in set(train_norm) & set(eq_norm):
        errors.append(f"train/eval_quality overlap: {train_norm[k]!r} vs {eq_norm[k]!r}")
    for k in set(test_norm) & set(eq_norm):
        errors.append(f"test/eval_quality overlap: {test_norm[k]!r} vs {eq_norm[k]!r}")
    for k in set(train_norm) & set(hum_norm):
        errors.append(f"train/human overlap: {train_norm[k]!r} vs {hum_norm[k]!r}")
    for k in set(test_norm) & set(hum_norm):
        errors.append(f"test/human overlap: {test_norm[k]!r} vs {hum_norm[k]!r}")
    return errors


def _load_human_texts(human_manifest: pathlib.Path | None) -> list[str]:
    if human_manifest is None or not human_manifest.is_file():
        return []
    from ane_weights.gptq import manifest_rows

    return [entry.get("ref", entry.get("text", "")) for entry in manifest_rows(human_manifest)]


def verify_all_splits_disjoint(human_manifest: pathlib.Path | None = None) -> None:
    train_texts = [t for _, t in TRAIN_PROMPTS]
    pause_texts = [" ".join(clauses) for clauses in PAUSE_TEST_PROMPTS]
    pause_clauses = [c for clauses in PAUSE_TEST_PROMPTS for c in clauses]
    test_texts = [
        *TECHNICAL_TEST_PROMPTS,
        *NUMBERS_TEST_PROMPTS,
        *pause_texts,
        *pause_clauses,
        *NOISY_REVERB_TEST_PROMPTS,
    ]
    if len(set(train_texts)) != len(train_texts):
        raise ValueError("duplicate sentences detected inside TRAIN_PROMPTS")
    speech_refs = [*TECHNICAL_TEST_PROMPTS, *NUMBERS_TEST_PROMPTS, *pause_texts, *NOISY_REVERB_TEST_PROMPTS]
    if len(set(speech_refs)) != len(speech_refs):
        raise ValueError("duplicate sentences detected inside TEST_SPEECH_PROMPTS")

    violations = collect_disjointness_violations(
        train_texts,
        test_texts,
        _eval_quality_texts(),
        _load_human_texts(human_manifest),
    )
    if violations:
        raise ValueError("prompt disjointness violated:\n" + "\n".join(violations[:10]))



def _apply_train_condition(
    rng: np.random.Generator,
    clean_trimmed: np.ndarray,
    condition: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    base = scale_to_active_rms(clean_trimmed, target_rms=0.125, peak_limit=0.85)
    if condition == "clean":
        return pad_room_floor(rng, base, lead_s=0.30, tail_s=0.35), {}
    if condition == "noise_hvac":
        snr_db = round(float(rng.uniform(12.0, 20.0)), 2)
        padded = pad_room_floor(rng, base, lead_s=0.25, tail_s=0.30)
        noisy = apply_snr_noise(rng, padded, snr_db=snr_db, dc_offset=float(rng.uniform(0.0, 0.012)))
        return noisy, {"snr_db": snr_db}
    if condition == "reverb":
        rt60_s = round(float(rng.uniform(0.35, 0.50)), 3)
        rev = apply_room_reverb(rng, base, rt60_s=rt60_s)
        return pad_room_floor(rng, rev, lead_s=0.25, tail_s=0.35), {"rt60_s": rt60_s}
    if condition == "tail_breath":
        tail_s = round(float(rng.uniform(0.45, 1.05)), 2)
        out = add_tail_silence_and_breath(
            rng,
            base,
            lead_s=float(rng.uniform(0.20, 0.40)),
            tail_s=tail_s,
            breath_rms=float(rng.uniform(0.022, 0.036)),
            include_click=bool(rng.random() < 0.4),
        )
        return out, {"tail_s": tail_s}
    raise ValueError(f"unknown train condition: {condition!r}")


def generate_corpus(
    out_dir: pathlib.Path,
    synth: Synthesizer,
    *,
    num_clips: int = 320,
    seed: int = 20261203,
    human_manifest: pathlib.Path | None = pathlib.Path(DEFAULT_HUMAN_MANIFEST),
) -> dict[str, Any]:
    """Generates ``num_clips`` (default 320) 16 kHz mono PCM16 WAVs + ``manifest.json``."""
    if num_clips < 1:
        raise ValueError(f"num_clips must be >= 1, got {num_clips}")
    verify_all_splits_disjoint(human_manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    conditions = ("clean", "noise_hvac", "reverb", "tail_breath")
    clips: list[dict[str, Any]] = []
    voices_seen: set[str] = set()

    for idx in range(num_clips):
        prompt_group, text = TRAIN_PROMPTS[idx % len(TRAIN_PROMPTS)]
        voice = KOKORO_VOICES[(idx + (idx // len(KOKORO_VOICES)) * 3) % len(KOKORO_VOICES)]
        base_speed = SPEED_LEVELS[(idx * 5 + idx // len(KOKORO_VOICES)) % len(SPEED_LEVELS)]
        jitter = float(rng.uniform(-0.015, 0.015))
        speed = round(min(SPEED_MAX, max(SPEED_MIN, base_speed + jitter)), 3)
        condition = conditions[idx % len(conditions)]

        raw_16k, actual_voice = synth.synthesize(text, voice=voice, speed=speed)
        trimmed = trim_edges(raw_16k)
        audio, cond_meta = _apply_train_condition(rng, trimmed, condition)

        wav_path = (clips_dir / f"train_{idx:04d}.wav").resolve()
        write_wav_f32(wav_path, audio)
        dur_s = round(len(audio) / RATE, 3)
        voices_seen.add(actual_voice)
        entry: dict[str, Any] = {
            "id": f"train_{idx:04d}",
            "wav": str(wav_path),
            "text": text,
            "voice": actual_voice,
            "speed": speed,
            "condition": condition,
            "prompt_group": prompt_group,
            "duration_s": dur_s,
            **cond_meta,
        }
        clips.append(entry)
        if (idx + 1) % 40 == 0 or idx + 1 == num_clips:
            print(f"  [generate-corpus] {idx + 1}/{num_clips} clips synthesized", file=sys.stderr, flush=True)

    manifest = {
        "sample_rate": RATE,
        "tts_backend": synth.backend_name,
        "seed": seed,
        "total_clips": len(clips),
        "total_duration_s": round(sum(c["duration_s"] for c in clips), 2),
        "voices": sorted(voices_seen),
        "conditions": list(conditions),
        "clips": clips,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

def add_tts_arguments(parser: argparse.ArgumentParser) -> None:
    """Synthesizer selection and disjointness-manifest arguments shared by every command that speaks prompts."""
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Kokoro ONNX model & voices cache directory")
    parser.add_argument(
        "--tts-backend",
        choices=("auto", "kokoro", "piper", "say"),
        default="auto",
        help="TTS backend selection (auto prefers Kokoro-82M and falls back offline)",
    )
    parser.add_argument("--piper-model", default=None, help="Optional .onnx voice path for piper-tts fallback")
    parser.add_argument(
        "--human-manifest",
        default=DEFAULT_HUMAN_MANIFEST,
        help="Path to LibriSpeech human manifest checked for prompt disjointness",
    )


def synthesizer_from_args(args: argparse.Namespace) -> Synthesizer:
    """The synthesizer selected by parsed `add_tts_arguments` arguments."""
    piper_model = pathlib.Path(args.piper_model) if args.piper_model else None
    return build_synthesizer(args.tts_backend, pathlib.Path(args.cache_dir), piper_model=piper_model)


def human_manifest_from_args(args: argparse.Namespace) -> pathlib.Path | None:
    """The LibriSpeech manifest named by parsed `add_tts_arguments` arguments, None when disabled with ''."""
    return pathlib.Path(args.human_manifest) if args.human_manifest else None


def add_tts_corpus_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights tts-corpus`."""
    parser.add_argument("--out-dir", default=DEFAULT_TRAIN_DIR, help="Corpus directory (clips/ and manifest.json)")
    parser.add_argument("--num-clips", type=int, default=320, help="Number of clips to synthesize")
    parser.add_argument("--seed", type=int, default=20261203, help="Seed of the acoustic conditions")
    add_tts_arguments(parser)


def run_tts_corpus_args(args: argparse.Namespace) -> int:
    """Synthesizes the corpus described by parsed `add_tts_corpus_arguments` arguments."""
    manifest = generate_corpus(
        pathlib.Path(args.out_dir),
        synthesizer_from_args(args),
        num_clips=args.num_clips,
        seed=args.seed,
        human_manifest=human_manifest_from_args(args),
    )
    print(
        f"Generated {manifest['total_clips']} clips ({manifest['total_duration_s']:.1f} s) "
        f"using {manifest['tts_backend']} -> {args.out_dir}/manifest.json"
    )
    return 0
