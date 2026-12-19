extends Button

const WONDER_STEERING = preload( "res://WonderSteering.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = WONDER_STEERING.instantiate()
