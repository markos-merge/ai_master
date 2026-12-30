extends Button

const ARRIVE_SCENE = preload( "res://worlds/arrive/arrive.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = ARRIVE_SCENE.instantiate()
