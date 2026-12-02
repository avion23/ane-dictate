-- ane-dictate: press F18 (the remapped MacBook dictation key) or Ctrl+Cmd+D to start dictating, press again to
-- transcribe on the Neural Engine and paste; Escape while listening cancels. Needs `ane-dictate serve` running.

local BIN = "/opt/homebrew/bin/ane-dictate"
local PASTE_RESTORE_DELAY = 0.5 -- seconds before the previous clipboard comes back

local state = "idle" -- idle | starting | listening | transcribing | aborting
local cancel

local function alert(message, seconds)
  hs.alert.closeAll(0)
  hs.alert.show(message, seconds or 1)
end

local function run(command, done)
  local task = hs.task.new(BIN, function(code, stdout, stderr)
    done(code == 0, code == 0 and stdout or stderr)
  end, { command })
  if not task or not task:start() then
    done(false, "cannot run " .. BIN)
  end
end

local function fail(message)
  state = "idle"
  cancel:disable()
  alert("Dictation: " .. (message:gsub("%s+$", "")), 3)
end

local function paste(text)
  local saved = hs.pasteboard.readAllData()
  hs.pasteboard.setContents(text)
  hs.eventtap.keyStroke({ "cmd" }, "v", 0)
  hs.timer.doAfter(PASTE_RESTORE_DELAY, function()
    if saved and next(saved) then
      hs.pasteboard.writeAllData(saved)
    else
      hs.pasteboard.clearContents()
    end
  end)
end

local function toggleDictation()
  if state == "idle" then
    state = "starting"
    run("start", function(ok, output)
      -- After a Hammerspoon reload the daemon may still be recording: adopt that session.
      if not ok and not output:find("already recording", 1, true) then return fail(output) end
      state = "listening"
      cancel:enable()
      alert("Listening...", 60 * 5)
    end)
  elseif state == "listening" then
    state = "transcribing"
    cancel:disable()
    alert("Transcribing...", 30)
    run("stop", function(ok, output)
      if not ok then return fail(output) end
      state = "idle"
      local text = output:gsub("%s+$", "")
      if text == "" then return alert("No speech") end
      paste(text)
      alert("Done", 0.6)
    end)
  end
end

cancel = hs.hotkey.new({}, "escape", function()
  cancel:disable()
  state = "aborting" -- ignore the toggle until the daemon has really stopped
  alert("Cancelled", 0.6)
  run("abort", function() state = "idle" end)
end)

hs.hotkey.bind({}, "f18", toggleDictation)
hs.hotkey.bind({ "ctrl", "cmd" }, "d", toggleDictation)
