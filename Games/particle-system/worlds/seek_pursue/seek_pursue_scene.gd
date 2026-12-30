extends Node2D
## Wires the seek, pursue and flee steering behaviours for the demo.
##
## The red triangle riding the PathFollow2D is the target. The blue triangle
## seeks it, the green triangle pursues its predicted position, and the orange
## triangle starts at the centre of the path and flees from it.
##
## A tuning panel is built at runtime with one max-acceleration slider and one
## speed-limiter slider per agent. Changes apply to the live behaviour node and
## agent, so the effect is visible while the scene is running. A speed-limiter
## slider at 0 means "no limit", which maps back to -1 on the agent.

const SeekBehaviourScript := preload("res://steering/seek_behaviour.gd")
const PursueBehaviourScript := preload("res://steering/pursue_behaviour.gd")
const FleeBehaviourScript := preload("res://steering/flee_behaviour.gd")

const SLIDER_STEP: float = 5.0
const PANEL_WIDTH: float = 340.0
const PANEL_MARGIN: float = 12.0
const SLIDER_HEIGHT: float = 16.0
const VALUE_LABEL_WIDTH: float = 90.0

## Agent that chases the target's current position.
@export var seeker: Node2D
## Agent that chases the target's predicted position.
@export var pursuer: Node2D
## Agent that runs away from the target. Placed at the path centre on start.
@export var fleer: Node2D
## Moving target, driven by the PathFollow2D.
@export var target: Node2D
## Node reporting the target's velocity, normally the PathFollow2D.
@export var target_velocity_source: Node
## Starting acceleration budget for all three agents, in px/s^2. The per-agent
## sliders override it at runtime.
@export var max_accel: float = 100.0
## Top of the max-acceleration sliders, in px/s^2.
@export var accel_slider_max: float = 1000.0
## Top of the speed-limiter sliders, in px/s. Zero on a slider means no limit.
@export var speed_slider_max: float = 1000.0
## Build the per-agent tuning sliders.
@export var show_tuning_panel: bool = true
## Furthest ahead, in seconds, that pursue predicts the target.
@export var max_prediction: float = 1.0
## Place `fleer` at the centre of the path's bounds before starting.
@export var flee_at_path_center: bool = true


func _ready() -> void:
	if seeker == null:
		seeker = $Seeker
	if pursuer == null:
		pursuer = $PursueTriangle
	if fleer == null:
		fleer = $FleeTriangle
	if target == null:
		target = $PathFollowingTriangle/PathFollow2D/triangle_object
	if target_velocity_source == null:
		target_velocity_source = $PathFollowingTriangle/PathFollow2D

	if flee_at_path_center and is_instance_valid(fleer):
		_place_at_path_center(fleer)

	var seek := SeekBehaviourScript.new()
	seek.name = "SeekBehaviour"
	seek._target = target
	seek._max_accel = max_accel
	_wire(seeker, seek)

	var pursue := PursueBehaviourScript.new()
	pursue.name = "PursueBehaviour"
	pursue._target = target
	pursue._velocity_source = target_velocity_source
	pursue._max_accel = max_accel
	pursue._max_prediction = max_prediction
	_wire(pursuer, pursue)

	var flee := FleeBehaviourScript.new()
	flee.name = "FleeBehaviour"
	flee._target = target
	flee._max_accel = max_accel
	_wire(fleer, flee)

	if show_tuning_panel:
		_build_tuning_panel([
			{ "title": "Seeker", "color": Color(0.55, 0.65, 1.0), "agent": seeker, "behaviour": seek },
			{ "title": "PursueTriangle", "color": Color(0.3, 0.95, 0.45), "agent": pursuer, "behaviour": pursue },
			{ "title": "FleeTriangle", "color": Color(1.0, 0.68, 0.25), "agent": fleer, "behaviour": flee },
		])


func _wire(agent: Node2D, behaviour: Node) -> void:
	if not is_instance_valid(agent):
		return

	agent.add_child(behaviour)
	if agent.has_method("add_behaviour"):
		agent.call("add_behaviour", behaviour)
	else:
		var behaviours = agent.get("behaviours")
		if behaviours is Array:
			behaviours.append(behaviour)


func _place_at_path_center(agent: Node2D) -> void:
	var path := get_node_or_null("PathFollowingTriangle") as Path2D
	if path == null or path.curve == null:
		return

	var points := path.curve.get_baked_points()
	if points.is_empty():
		return

	var bounds := Rect2(points[0], Vector2.ZERO)
	for point in points:
		bounds = bounds.expand(point)
	agent.global_position = bounds.get_center()


func _build_tuning_panel(entries: Array) -> void:
	var layer := CanvasLayer.new()
	layer.name = "TuningUI"
	layer.layer = 10
	add_child(layer)

	# Anchored to the top-right corner so the agents near the path centre keep
	# their starting positions visible.
	var panel := PanelContainer.new()
	panel.name = "TuningPanel"
	panel.custom_minimum_size = Vector2(PANEL_WIDTH, 0.0)
	panel.anchor_left = 1.0
	panel.anchor_right = 1.0
	panel.offset_left = -(PANEL_WIDTH + PANEL_MARGIN)
	panel.offset_right = -PANEL_MARGIN
	panel.offset_top = PANEL_MARGIN
	panel.offset_bottom = PANEL_MARGIN
	layer.add_child(panel)

	var margin := MarginContainer.new()
	for side in ["margin_left", "margin_top", "margin_right", "margin_bottom"]:
		margin.add_theme_constant_override(side, 12)
	panel.add_child(margin)

	var column := VBoxContainer.new()
	column.name = "Rows"
	column.add_theme_constant_override("separation", 4)
	margin.add_child(column)

	var heading := Label.new()
	heading.text = "Steering tuning"
	heading.add_theme_font_size_override("font_size", 16)
	column.add_child(heading)

	for entry in entries:
		_add_agent_controls(column, entry)


func _add_agent_controls(column: VBoxContainer, entry: Dictionary) -> void:
	var agent: Node2D = entry["agent"]
	var behaviour: Node = entry["behaviour"]
	if not is_instance_valid(agent) or not is_instance_valid(behaviour):
		return
	if not ("speed_limiter" in agent) or not ("_max_accel" in behaviour):
		return

	var spacer := Control.new()
	spacer.custom_minimum_size = Vector2(0.0, 6.0)
	column.add_child(spacer)

	var title := Label.new()
	title.text = entry["title"]
	title.add_theme_color_override("font_color", entry["color"])
	title.add_theme_font_size_override("font_size", 14)
	column.add_child(title)

	var set_accel := func(value: float) -> void:
		behaviour.set("_max_accel", value)
	var format_accel := func(value: float) -> String:
		return "%.0f px/s²" % value
	_add_slider(
		column,
		"%sMaxAcceleration" % entry["title"],
		"Max acceleration",
		float(behaviour.get("_max_accel")),
		0.0,
		accel_slider_max,
		set_accel,
		format_accel
	)

	var current_limit: float = float(agent.get("speed_limiter"))
	if current_limit <= 0.0:
		current_limit = 0.0

	var set_limit := func(value: float) -> void:
		agent.set("speed_limiter", value if value > 0.0 else -1.0)
	var format_limit := func(value: float) -> String:
		return "no limit" if value <= 0.0 else "%.0f px/s" % value
	_add_slider(
		column,
		"%sSpeedLimiter" % entry["title"],
		"Speed limiter",
		current_limit,
		0.0,
		speed_slider_max,
		set_limit,
		format_limit
	)


func _add_slider(
	column: VBoxContainer,
	slider_name: String,
	title: String,
	initial: float,
	slider_min: float,
	slider_max: float,
	on_change: Callable,
	format_value: Callable
) -> void:
	var row := HBoxContainer.new()
	column.add_child(row)

	var label := Label.new()
	label.text = title
	label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(label)

	var value_label := Label.new()
	value_label.text = format_value.call(initial)
	value_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	value_label.custom_minimum_size = Vector2(VALUE_LABEL_WIDTH, 0.0)
	row.add_child(value_label)

	var slider := HSlider.new()
	slider.name = slider_name
	slider.min_value = slider_min
	slider.max_value = slider_max
	slider.step = SLIDER_STEP
	slider.value = clampf(initial, slider_min, slider_max)
	slider.custom_minimum_size = Vector2(0.0, SLIDER_HEIGHT)
	slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	slider.tooltip_text = title
	column.add_child(slider)

	slider.value_changed.connect(func(value: float) -> void:
		value_label.text = format_value.call(value)
		on_change.call(value))
