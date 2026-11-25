import {
  siPython,
  siPytorch,
  siOpencv,
  siFastapi,
  siSqlite,
} from "simple-icons";

export type TechIcon = {
  label: string;
  /** 24x24 viewBox path data. */
  path: string;
};

/** YOLO has no SimpleIcons mark — this is a bespoke bounding-box glyph
 *  (object detection), not a copied brand logo. */
const yoloBox =
  "M3 3h5V1.4H1.4V8H3V3zm13 0h5v5h1.6V1.4H16V3zM3 16H1.4v6.6H8V21H3v-5zm18 0v5h-5v1.6h6.6V16H21zM8.2 8.2h7.6v7.6H8.2V8.2z";

export const techIcons: TechIcon[] = [
  { label: "Python", path: siPython.path },
  { label: "PyTorch", path: siPytorch.path },
  { label: "Ultralytics YOLO", path: yoloBox },
  { label: "OpenCV", path: siOpencv.path },
  { label: "FastAPI", path: siFastapi.path },
  { label: "SQLite", path: siSqlite.path },
];
