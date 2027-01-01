extends StaticBody3D

signal character_entered(character: Node3D)
signal character_exited(character: Node3D)

const NEAR_META := &"near_obstacle"

@onready var _sensor: Area3D = $Sensor


func _ready() -> void:
	add_to_group(&"obstacles")
	_sensor.body_entered.connect(_on_body_entered)
	_sensor.body_exited.connect(_on_body_exited)


func _on_body_entered(body: Node3D) -> void:
	if body is CharacterBody3D:
		body.set_meta(NEAR_META, self)
		character_entered.emit(body)


func _on_body_exited(body: Node3D) -> void:
	if body is CharacterBody3D:
		if body.has_meta(NEAR_META) and body.get_meta(NEAR_META) == self:
			body.remove_meta(NEAR_META)
		character_exited.emit(body)
