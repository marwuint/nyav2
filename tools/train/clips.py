#!/usr/bin/env python3
"""Fetch the training clips of the decision models.

    tools/train/clips.py fetch [--out DIR] [--jobs N] [NAME ...]
    tools/train/clips.py list

Each clip is a short excerpt of a public sequence under media.xiph.org, read with ffmpeg and
stored as 10-bit 4:2:0 Y4M in DIR (default test/Sources/train, which git ignores). A finished
file is not fetched again. The clips used to measure the encoder (test/Sources/variety and
test/Sources/aomctc, and other excerpts of the same sequences) must never be listed here.

`VALIDATION` names the clips that training holds out to choose models and thresholds.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DERF = "https://media.xiph.org/video/derf/y4m/"
NETFLIX = "https://media.xiph.org/video/derf/"
TWITCH = "https://media.xiph.org/video/derf/twitch/y4m/"
CTC = "https://media.xiph.org/video/aomctc/test_set/"


@dataclasses.dataclass(frozen=True)
class Clip:
    name: str
    url: str
    # Seconds into the sequence, and pictures kept.
    start: float = 1.0
    frames: int = 33


CLIPS = (
    # Natural, 1080p.
    Clip("in_to_tree_1080p50", DERF + "in_to_tree_1080p50.y4m", 3.0),
    Clip("park_joy_1080p50", DERF + "park_joy_1080p50.y4m", 2.0),
    Clip("rush_hour_1080p25", DERF + "rush_hour_1080p25.y4m", 4.0),
    Clip("station2_1080p25", DERF + "station2_1080p25.y4m", 3.0),
    Clip("sunflower_1080p25", DERF + "sunflower_1080p25.y4m", 5.0),
    Clip("tractor_1080p25", DERF + "tractor_1080p25.y4m", 6.0),
    Clip("aspen_1080p30", DERF + "aspen_1080p.y4m", 4.0),
    Clip("red_kayak_1080p30", DERF + "red_kayak_1080p.y4m", 6.0),
    Clip("speed_bag_1080p30", DERF + "speed_bag_1080p.y4m", 5.0),
    Clip("touchdown_pass_1080p30", DERF + "touchdown_pass_1080p.y4m", 8.0),
    Clip("snow_mnt_1080p30", DERF + "snow_mnt_1080p.y4m", 3.0),
    Clip("west_wind_easy_1080p30", DERF + "west_wind_easy_1080p.y4m", 4.0),
    Clip("controlled_burn_1080p30", DERF + "controlled_burn_1080p.y4m", 9.0),
    Clip("factory_1080p30", DERF + "factory_1080p30.y4m", 10.0),
    Clip("motorcycle_1080p30", CTC + "a2_2k/Motorcycle_1920x1080_30fps_8bit.y4m"),
    Clip("mountain_bike_1080p30", CTC + "a2_2k/MountainBike_1920x1080_30fps_8bit.y4m"),
    Clip("skater_1080p30", CTC + "a2_2k/Skater227_1920x1080_30fps.y4m"),
    Clip("trees_and_grass_1080p30", CTC + "a2_2k/TreesAndGrass_1920_1080_30fps_8bit.y4m"),
    Clip("walking_in_street_1080p30", CTC + "a2_2k/WalkingInStreet_1920x1080_30fps.y4m"),
    Clip("world_cup_1080p30", CTC + "a2_2k/WorldCup_1920x1080_30p.y4m"),
    Clip("tunnel_flag_1080p60", CTC + "a2_2k/TunnelFlag_1920x1080_5994_10bit_420.y4m"),
    Clip("carnaby_1920p60", CTC + "a2_2k/Vertical_Carnaby_1080x1920_5994.y4m"),
    Clip("dinner_scene_1080p30", CTC + "a2_2k/DinnerSceneCropped_1920x1080_2997fps_10bit_420.y4m"),
    # Compressed, noisy or shaky sources.
    Clip("concert_1080p25", CTC + "e_nonpristine/Artistic_Concert_1920x1080_25fps.y4m"),
    Clip("noise_ocean_1080p60", CTC + "e_nonpristine/Noise_Ocean_1920x1080_60fps.y4m"),
    Clip("noise_soccer_1080p50", CTC + "e_nonpristine/Noise_Soccer_1920x1080_50fps.y4m"),
    Clip("shaky_quad_1080p30", CTC + "e_nonpristine/Shaky_Quad_1920x1080_30fps.y4m"),
    Clip("shaky_walk_1080p25", CTC + "e_nonpristine/Shaky_Walk_1920x1080_25fps.y4m"),
    Clip("news_intro_720p30", CTC + "e_nonpristine/MixedCoding_NewsIntroAnchor_1280x720_2997fps.y4m"),
    # Animation, rendered and game content.
    Clip("crayon_1080p24", CTC + "e_nonpristine/Noise_AnimationCrayon_1920x1080_2398fps.y4m"),
    Clip("noise_animation_720p24", CTC + "e_nonpristine/Noise_Animation_1280x720_2398fps.y4m"),
    Clip("euro_truck_1080p60", CTC + "b1_syn/EuroTruckSimulator2_1920x1080p60.y4m"),
    Clip("starcraft_1080p60", CTC + "b1_syn/STARCRAFT_1080p60.y4m"),
    Clip("witcher3_1080p60", CTC + "b1_syn/WITCHER3_1920x1080_60_8bit_420.y4m"),
    Clip("sniper_1080p30", CTC + "b1_syn/Sniper_1920x1080P_30fps_8bit.y4m"),
    Clip("glass_half_1080p24", CTC + "b1_syn/GlassHalf_1920x1080p_24p_8bit_420.y4m"),
    Clip("life_1080p30", CTC + "b1_syn/Life_1080p30.y4m", 3.0),
    Clip("cosmos_858p25", CTC + "b1_syn/CosmosTreeTrunk_sdr_2048x858_25_8bit.y4m"),
    Clip("csgo_1080p60", TWITCH + "CSGO.y4m", 5.0),
    Clip("gtav_1080p60", TWITCH + "GTAV.y4m", 5.0),
    Clip("hearthstone_1080p60", TWITCH + "Hearthstone.y4m", 5.0),
    Clip("rust_1080p60", TWITCH + "RUST.y4m", 5.0),
    Clip("fallout4_1080p60", TWITCH + "Fallout4.y4m", 5.0),
    # Screen content.
    Clip("debugging_1080p30", CTC + "b2_scc/Debugging_1920x1080_30fps_8bit_420.y4m"),
    Clip("slides1_1080p30", CTC + "b2_scc/Slides1_1920x1080_30fps_8bit_420.y4m"),
    Clip("slides2_1080p30", CTC + "b2_scc/Slides2r_1920x1080_30fps_8bit_420.y4m"),
    Clip("mobile_sharing", CTC + "b2_scc/MobileDeviceScreenSharing.y4m"),
    Clip("scene_composition1", CTC + "b2_scc/SceneComposition_1.y4m"),
    Clip("scene_composition2", CTC + "b2_scc/SceneComposition_2.y4m"),
    # 720p and below.
    Clip("johnny_720p60", DERF + "Johnny_1280x720_60.y4m", 2.0),
    Clip("four_people_720p60", DERF + "FourPeople_1280x720_60.y4m", 2.0),
    Clip("vidyo3_720p60", DERF + "vidyo3_720p_60fps.y4m", 2.0),
    Clip("vidyo4_720p60", DERF + "vidyo4_720p_60fps.y4m", 2.0),
    Clip("mobcal_720p50", DERF + "720p50_mobcal_ter.y4m", 2.0),
    Clip("parkrun_720p50", DERF + "720p50_parkrun_ter.y4m", 2.0),
    Clip("shields_720p50", DERF + "720p50_shields_ter.y4m", 2.0),
    Clip("stockholm_720p60", DERF + "720p5994_stockholm_ter.y4m", 2.0),
    Clip("red_kayak_360p30", CTC + "a4_360p/RedKayak_360_2997.y4m"),
    Clip("snow_mountain_360p30", CTC + "a4_360p/SnowMountain_640x360_2997.y4m"),
    Clip("speed_bag_360p30", CTC + "a4_360p/SpeedBag_640x360_2997.y4m"),
    Clip("stockholm_360p60", CTC + "a4_360p/Stockholm_640x360_5994.y4m"),
    Clip("touchdown_360p30", CTC + "a4_360p/TouchdownPass_640x360_2997.y4m"),
    Clip("city_576p60", DERF + "city_4cif.y4m", 2.0),
    Clip("crew_576p60", DERF + "crew_4cif.y4m", 2.0),
    Clip("harbour_576p60", DERF + "harbour_4cif.y4m", 2.0),
    Clip("soccer_576p60", DERF + "soccer_4cif.y4m", 2.0),
    Clip("ice_576p60", DERF + "ice_4cif.y4m", 2.0),
    Clip("foreman_288p30", DERF + "foreman_cif.y4m", 2.0),
    Clip("mobile_288p30", DERF + "mobile_cif.y4m", 2.0),
    Clip("paris_288p30", DERF + "paris_cif.y4m", 2.0),
    # 2160p: one mini-GOP each.
    Clip("bar_scene_2160p60", NETFLIX + "Chimera/Netflix_BarScene_4096x2160_60fps_10bit_420.y4m", 2.0, 17),
    Clip("crosswalk_2160p60", NETFLIX + "ElFuente/Netflix_Crosswalk_4096x2160_60fps_10bit_420.y4m", 2.0, 17),
    Clip("dancers_2160p60", NETFLIX + "Chimera/Netflix_Dancers_4096x2160_60fps_10bit_420.y4m", 2.0, 17),
    Clip("tango_2160p60", NETFLIX + "ElFuente/Netflix_Tango_4096x2160_60fps_10bit_420.y4m", 2.0, 17),
    Clip("pier_seaside_2160p60", NETFLIX + "Chimera/Netflix_PierSeaside_4096x2160_60fps_10bit_420.y4m", 2.0, 17),
    Clip(
        "square_timelapse_2160p60",
        NETFLIX + "ElFuente/Netflix_SquareAndTimelapse_4096x2160_60fps_10bit_420.y4m",
        2.0,
        17,
    ),
    Clip("wind_nature_2160p60", NETFLIX + "Chimera/Netflix_WindAndNature_4096x2160_60fps_10bit_420.y4m", 2.0, 17),
    Clip("park_joy_2160p50", DERF + "park_joy_2160p50.y4m", 5.0, 17),
    Clip("shaky_baseball_2160p60", CTC + "e_nonpristine/Shaky_Baseball_3840x2160_5994fps.y4m", 1.0, 17),
)

# Clips already under test/Sources that are training material too.
LOCAL = (
    "blue_sky_1080p25-48f-10b",
    "crowd_run_1080p50-48f-10b",
    "old_town_cross_1080p50-48f-10b",
    "overgeared_1080p24-48f-10b",
    "overgeared_vortex_1080p24-48f-10b",
    "sintel_trailer_2k_1080p24-48f-10b",
)

# Held out of the fit: thresholds and model choices are made on these.
VALIDATION = (
    "rush_hour_1080p25",
    "skater_1080p30",
    "shaky_walk_1080p25",
    "witcher3_1080p60",
    "slides2_1080p30",
    "vidyo4_720p60",
    "soccer_576p60",
    "tango_2160p60",
    "old_town_cross_1080p50-48f-10b",
    "overgeared_vortex_1080p24-48f-10b",
)


def clip_path(out: pathlib.Path, clip: Clip) -> pathlib.Path:
    return out / f"{clip.name}.y4m"


def fetch(out: pathlib.Path, clip: Clip) -> str:
    target = clip_path(out, clip)
    if target.exists():
        return f"{clip.name}: present"
    partial = target.with_suffix(".part.y4m")
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-user_agent", "ffmpeg",
        "-ss", str(clip.start), "-i", clip.url, "-frames:v", str(clip.frames),
        "-pix_fmt", "yuv420p10le", "-strict", "-1", "-y", str(partial),
    ]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0 or not partial.exists():
        partial.unlink(missing_ok=True)
        return f"{clip.name}: failed: {done.stderr.strip()[-200:]}"
    os.replace(partial, target)
    return f"{clip.name}: {target.stat().st_size >> 20} MiB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("--out", type=pathlib.Path, default=ROOT / "test" / "Sources" / "train")
    get.add_argument("--jobs", type=int, default=2)
    get.add_argument("names", nargs="*")
    sub.add_parser("list")
    args = parser.parse_args()
    if args.command == "list":
        for clip in CLIPS:
            held = " validation" if clip.name in VALIDATION else ""
            print(f"{clip.name}\t{clip.frames}\t{clip.url}{held}")
        return 0
    chosen = [c for c in CLIPS if not args.names or c.name in args.names]
    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for line in pool.map(lambda c: fetch(args.out, c), chosen):
            print(line, flush=True)
            failed += "failed" in line
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
