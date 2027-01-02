extends Area3D
## Sensor area for obstacles and walls: adds its target to any
## CharacterBody3D's `close_objects` dictionary while the body is inside,
## and removes it on exit.

@export var target_path: NodePath = ^""

@onready var _target: Node3D = get_node_or_null(target_path)


func _ready() -> void:
	body_entered.connect(_on_body_entered)
	body_exited.connect(_on_body_exited)


func _on_body_entered(body: Node3D) -> void:
	if body is CharacterBody3D and is_instance_valid(_target) and "close_objects" in body:
		var close_objects: Dictionary = body.get("close_objects")
		close_objects[_target] = true


func _on_body_exited(body: Node3D) -> void:
	if body is CharacterBody3D and is_instance_valid(_target) and "close_objects" in body:
		var close_objects: Dictionary = body.get("close_objects")
		close_objects.erase(_target)
