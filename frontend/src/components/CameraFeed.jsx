import Webcam from "react-webcam";

function CameraFeed() {
  return (
    <div>
      <Webcam
        audio={false}
        width={640}
        height={480}
        mirrored={true}
      />
    </div>
  );
}

export default CameraFeed;