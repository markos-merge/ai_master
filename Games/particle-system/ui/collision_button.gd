extends Button

const COLLISION_WORLD = preload( "res://worlds/collision_2d/collision_world.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = COLLISION_WORLD.instantiate()
