import { PluginManager, Hook } from "@server/utils/PluginManager";
import config from "../plugin.json";
import HybridSearchProvider from "./HybridSearchProvider";

const provider = new HybridSearchProvider();

PluginManager.add([
  {
    ...config,
    type: Hook.SearchProvider,
    value: provider,
  },
]);
