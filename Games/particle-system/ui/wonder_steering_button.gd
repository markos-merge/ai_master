extends Button

const WONDER_STEERING = preload( "res://worlds/wonder_steering/wonder_steering.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = WONDER_STEERING.instantiate()
