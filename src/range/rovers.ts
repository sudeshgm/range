// Names for the Mars rovers in a trace. The one place that maps a model key to what the UI prints.
// A trace key is "<model>" (the route-rule lap) or "<model>_<mode>" with mode straight | turn, e.g. "hydra_mdp_turn".
// A new model needs one line in ROVER_NAMES; until then its raw key is printed, so nothing is ever unlabelled.
// Keys here follow gpu_jobs/mars-three/registry.py (`registry.py names`); rovers.test.mjs checks they are all listed.

export const ROVER_NAMES: Record<string, string> = {
  djepa: "Drive-JEPA",
  ipad: "iPad",
  sgdrive: "SGDrive",
  ltf: "LTF",
  recogdrive: "ReCogDrive",
  hydra_mdp: "Hydra-MDP (camera only)",
  diffusiondrive: "DiffusionDrive",
  tcp: "TCP",
  vad: "VAD",
  uniad: "UniAD",
  gtrs_dense: "GTRS-Dense (camera only)",
  ego_mlp: "Ego MLP (blind)",
  prix: "PRIX",
  drivor: "DrivoR",
  gtrs_aug: "GTRS-Aug (camera only)",
  gtrs_dp: "GTRS-DP (camera only)",
  law: "LAW",
  ssr: "SSR",
  sparsedrive: "SparseDrive",
  ztrs: "ZTRS (RL-only Hydra)",
  drivesuprim: "DriveSuprim (V2-99)",
  simscale_dd: "SimScale DiffusionDrive (camera)",
  diffusiondrive_nusc: "DiffusionDrive (nuScenes)",
  clapad: "CLAP-AD (LTFv6)",
  veteranad: "VeteranAD+",
  simscale_gtrs: "SimScale GTRS-Dense",
  simscale_ltf: "SimScale LTF (camera)",
  ltfv7: "LTFv7 (BeyondDrive)",
  openpilot: "openpilot (comma.ai)",
  rapdino: "RAP-DINO (NAVSIM)",
  rapdino_waymo: "RAP-DINO (Waymo)",
  vira: "ViRA-Diffusion",
  argus_plus: "Argus+ (valeo.ai)",
  alpamayo2_edge: "Alpamayo 2 Edge",
  mirror_tied: "B1 mirror-tied",
  alpamayo15: "Alpamayo 1.5",
  simwam_waymo_rl: "SimWAM (Waymo RL)",
  simwam_waymo_il: "SimWAM (Waymo IL)",
  sparsedrive_v2: "SparseDriveV2",
  meanfuser: "MeanFuser",
  beyonddrive: "MeanFuser + BeyondDrive",
};

/** Suffix on the trace key -> what the UI prints. An unsuffixed key is the route-rule lap. */
export const MODE_SUFFIXES: Record<string, string> = {
  straight: "straight",
  turn: "turn",
  openscene_v3: "openscene v3",
  nusc3s_v3: "nuScenes v3",
};
export const ROUTE_RULE = "route-rule";

export type RoverKey = { model: string; mode: string };

export function parseRoverKey(key: string): RoverKey {
  for (const suffix of Object.keys(MODE_SUFFIXES)) {
    if (key.endsWith(`_${suffix}`) && key.length > suffix.length + 1) {
      return { model: key.slice(0, -(suffix.length + 1)), mode: MODE_SUFFIXES[suffix]! };
    }
  }
  return { model: key, mode: ROUTE_RULE };
}

export function modelName(model: string): string {
  return ROVER_NAMES[model] ?? model;
}

export function roverLabel(key: string): { name: string; mode: string; label: string } {
  const { model, mode } = parseRoverKey(key);
  const name = modelName(model);
  return { name, mode, label: `${name} · ${mode}` };
}

/** Distinct on the dark NASA ground; assigned by order in the trace, so a lap keeps its colour while a trace is loaded. */
export const LAP_COLORS = [
  "#ff8a3d", "#3fd0ff", "#ff5fb0", "#8be04e", "#ffd23f", "#9a8cff", "#2ee6c0",
  "#ff5d5d", "#d6d6d6", "#6ea8ff", "#c9a15a", "#b4ff9a", "#ff9ec7", "#59e0ff",
];

export function lapColor(index: number): string {
  return LAP_COLORS[index % LAP_COLORS.length]!;
}

export function outcomeText(meta: { progress_m?: number; need_m?: number; finished?: boolean; stop_reason?: string | null; lap_time_s?: number | null } | undefined): string | null {
  if (!meta || typeof meta.progress_m !== "number") return null;
  const of = typeof meta.need_m === "number" ? ` of ${Math.round(meta.need_m)} m` : " m";
  if (meta.finished) {
    const t = typeof meta.lap_time_s === "number" ? ` in ${meta.lap_time_s.toFixed(1)} s` : "";
    return `finished${t}`;
  }
  const why = meta.stop_reason ? meta.stop_reason.replace(/_/g, " ") : "stopped";
  return `${Math.round(meta.progress_m)}${of} · ${why}`;
}
