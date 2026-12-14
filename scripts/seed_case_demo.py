"""Insert a small, explicitly fictional cohort into the isolated demo database."""
from base64 import b64encode
from io import BytesIO

from PIL import Image, ImageDraw

from findkin.case_routes import ReportInput, add_report
from findkin.case_store import Case, Workspace, workspace_root


COHORT = (
    ("FK-DE00000000000001", "found", None, "2024-03-13T15:00:00+05:00",
     "2024-03-13T10:25:00+00:00", "Willow Community Park", 22, "Mint jacket", "Orange scarf", "#9ac5b0"),
    ("FK-DE00000000000002", "missing", "Fictional Rowan Vale", "2024-03-13",
     "2024-03-17T11:40:00+00:00", "Willow Community Park", 23, "Mint jacket and tan jeans", "Orange scarf", "#bbdacb"),
    ("FK-DE00000000000003", "found", None, "2024-03-14T12:00:00+05:00",
     "2024-03-14T07:30:00+00:00", "Oakridge Transit Hall", 60, "Blue sweater", "Pale glasses", "#c2c7d4"),
)


def synthetic_attachment(backdrop):
    image = Image.new("RGB", (240, 180), backdrop)
    drawing = ImageDraw.Draw(image)
    drawing.rounded_rectangle((46, 119, 193, 182), radius=21, fill="#335c4d")
    drawing.ellipse((88, 49, 152, 119), fill="#e5bd9e")
    drawing.rounded_rectangle((76, 114, 164, 128), radius=5, fill="#ca7038")
    with BytesIO() as output:
        image.save(output, "PNG")
        return b64encode(output.getvalue()).decode("ascii")


def main():
    workspace = Workspace(workspace_root(demo=True), demo=True)
    try:
        with workspace.sessions.begin() as session:
            for case_id, kind, name, occurred, submitted, location, age, clothing, detail, backdrop in COHORT:
                if session.get(Case, case_id) is not None:
                    continue
                report = ReportInput(kind=kind, name=name, occurred=occurred, age=age, location=location,
                                     clothing=clothing, distinguishing=detail,
                                     notes="Fictional classroom fixture with simulated submission dates.",
                                     contact="fixture@example.test", consent=True,
                                     photo_base64=synthetic_attachment(backdrop))
                add_report(session, report, submitted=submitted, case_id=case_id)
        print("Fictional demo cases are available:", ", ".join(row[0] for row in COHORT))
    finally:
        workspace.close()


if __name__ == "__main__":
    main()
