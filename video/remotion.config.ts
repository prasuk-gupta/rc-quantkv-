import { Config } from "@remotion/cli/config";

Config.setVideoImageFormat("jpeg");
Config.setConcurrency(3);   // 3 kept this machine inside its free RAM during a 38k-frame render
Config.setChromiumOpenGlRenderer("angle");
