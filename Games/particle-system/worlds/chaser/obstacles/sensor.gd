extends Area3D
## Sensor area for a wall: marks any CharacterBody3D that enters it with
## the `near_obstacle` meta pointing at the target wall node.

@export var target_path: NodePath = ^""

@onready var _target: Node3D = get_node_or_null(target_path)


func _ready() -> void:
	body_entered.connect(_on_body_entered)
	body_exited.connect(_on_body_exited)


func _on_body_entered(body: Node3D) -> void:
	if body is CharacterBody3D and is_instance_valid(_target):
		body.set_meta(&"near_obstacle", _target)


func _on_body_exited(body: Node3D) -> void:
	if body is CharacterBody3D and is_instance_valid(_target):
		if body.has_meta(&"near_obstacle") and body.get_meta(&"near_obstacle") == _target:
			body.remove_meta(&"near_obstacle")
