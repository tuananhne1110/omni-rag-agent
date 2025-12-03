-- Setup the extension.
--
local ext = get_current_extension_info()

project_ext(ext)

-- Link folders that should be packaged with the extension.
repo_build.prebuild_link {
    { "docs", ext.target_dir.."/docs" },
    { "data", ext.target_dir.."/data" },
    { "omni", ext.target_dir.."/omni" },
    { "nvidia_rag", ext.target_dir.."/nvidia_rag" },
}

-- UI is included in omni/ folder, no additional linking needed

