extends Button

const CHASER_SCENE = preload( "res://worlds/chaser/chaser.tscn" )

func _on_pressed() -> void:
	get_tree().current_scene.cur_world = CHASER_SCENE.instantiate()
