---
name: spot-fetch
description: Spot fetch across places — ONLY when the request names a place to go to ("bring me X from the workbench", "go to the shelf and get X"). A plain "pick up / grab X" with no place is NOT a fetch: call spot_arm(full_grasp_pipeline) directly, without this skill.
always: false
---

# Spot Fetch Skill

Use this skill only when the user asks the Spot robot to **go to a named place** and get an object
there. If the request names no place ("pick up the red cube", "grab the block"), the object is in
front of the robot: call `spot_arm(action="full_grasp_pipeline", object_name=...)` right away — do not
save or visit locations.

## When to use

- "Vá para a bancada e me traga o martelo"
- "Busque a garrafa na prateleira"
- "Fetch the [object] from [location]"

## Fetch sequence

If any step fails and its one retry also fails, report the exact error and stop.

### Step 0 — Check cameras
```
spot_perception(action="camera_status")
```

### Step 1 — Remember where to come back to (only if the object must be brought back)
Only when the user wants the object brought to them ("bring me", "traga"), save the current place
so you can return:
```
spot_location(action="save_current_as", name="origem", description="posição antes do fetch")
```
Skip this step for any other request. Never save, overwrite or delete other locations.

### Step 2 — Navigate to the named place
```
spot_location(action="go_to_location", name="<location_name>")
```
If the name is unknown or matches more than one saved place, list the candidates and ask the user.

### Step 3 — Grasp
```
spot_arm(action="full_grasp_pipeline", object_name="<object_name>")
```
It opens the gripper, goes to the home pose and runs segmentation → grasps → planning → execution.
The grasp is confirmed by the gripper reading in the result ("segurando algo"). If segmentation
does not find the object, tell the user it is not visible there — do not turn or move the base to
search for it (base moves are refused after an object was not found).

### Step 4 — Bring it back (only if Step 1 was done)
Navigate only after the gripper reading confirms the object is held:
```
spot_location(action="go_to_location", name="origem")
```
Before the base moves, the arm goes to the carry pose by itself with the gripper closed. Do not
call move_to_home, open_gripper or move_to_observe while holding the object unless the user asks
you to hand it over or release it.

## Example — "vá para a bancada e me traga o martelo"

1. `spot_perception(action="camera_status")`
2. `spot_location(action="save_current_as", name="origem")`
3. `spot_location(action="go_to_location", name="workbench")`
4. `spot_arm(action="full_grasp_pipeline", object_name="hammer")` → "segurando algo"
5. `spot_location(action="go_to_location", name="origem")`
→ "Trouxe o martelo da bancada — está na garra; quer que eu solte?"
