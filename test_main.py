import trimesh
import numpy as np
import plotly.graph_objects as go

def convert_obj_to_html(input_obj="output.obj", output_html="output.html"):
    mesh = trimesh.load(input_obj, force='mesh')

    # مدل رو ساده کنیم تا تعداد face کم بشه
    if len(mesh.faces) > 100000:
        print(f"Mesh has {len(mesh.faces)} faces, simplifying...")
        mesh = mesh.simplify_quadratic_decimation(50000)  # کاهش به 50k face

    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    i, j, k = faces[:,0], faces[:,1], faces[:,2]

    fig = go.Figure(data=[
        go.Mesh3d(
            x=verts[:,0],
            y=verts[:,1],
            z=verts[:,2],
            i=i, j=j, k=k,
            color='lightblue',
            opacity=0.5
        )
    ])
    fig.write_html(output_html)
    print(f"✅ Saved {output_html}")

if __name__ == "__main__":
    convert_obj_to_html("output.obj", "output.html")
